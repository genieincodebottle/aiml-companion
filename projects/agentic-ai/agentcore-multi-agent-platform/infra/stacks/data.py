"""Orders tables, policy documents and the Knowledge Base on S3 Vectors (no OpenSearch floor cost). Kept on `pause`."""
from __future__ import annotations

import aws_cdk as cdk
from aws_cdk import aws_bedrock as bedrock
from aws_cdk import aws_dynamodb as ddb
from aws_cdk import aws_iam as iam
from aws_cdk import aws_kms as kms
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_s3_deployment as s3deploy
from aws_cdk import aws_s3vectors as s3v
from constructs import Construct

from ..config import ROOT, Settings

EMBED_MODEL = "amazon.titan-embed-text-v2:0"
EMBED_DIM = 1024


class DataStack(cdk.Stack):
    def __init__(self, scope: Construct, id: str, *, settings: Settings, key: kms.IKey, **kw) -> None:
        super().__init__(scope, id, **kw)
        s = settings
        destroy = cdk.RemovalPolicy.DESTROY  # demo: everything goes on `destroy`

        self.orders = ddb.TableV2(
            self, "Orders", table_name=f"{s.prefix}-demo-orders",
            partition_key=ddb.Attribute(name="order_id", type=ddb.AttributeType.STRING),
            global_secondary_indexes=[ddb.GlobalSecondaryIndexPropsV2(
                index_name="by_customer",
                partition_key=ddb.Attribute(name="customer_id", type=ddb.AttributeType.STRING),
                sort_key=ddb.Attribute(name="placed_at", type=ddb.AttributeType.STRING),
            )],
            billing=ddb.Billing.on_demand(),
            encryption=ddb.TableEncryptionV2.customer_managed_key(key),
            removal_policy=destroy,
        )
        self.refunds = ddb.TableV2(
            self, "Refunds", table_name=f"{s.prefix}-demo-refunds",
            partition_key=ddb.Attribute(name="idempotency_key", type=ddb.AttributeType.STRING),
            billing=ddb.Billing.on_demand(),
            encryption=ddb.TableEncryptionV2.customer_managed_key(key),
            removal_policy=destroy,
        )

        docs = s3.Bucket(
            self, "PolicyDocs",
            encryption=s3.BucketEncryption.S3_MANAGED,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            removal_policy=destroy,
            auto_delete_objects=True,
        )
        s3deploy.BucketDeployment(
            self, "UploadKbDocs",
            sources=[s3deploy.Source.asset(str(ROOT / "data" / "kb"))],
            destination_bucket=docs, destination_key_prefix="kb/",
        )

        vbucket = s3v.CfnVectorBucket(self, "VectorBucket", vector_bucket_name=f"{s.prefix}-demo-vectors-{self.account}")
        vbucket.apply_removal_policy(destroy)
        index = s3v.CfnIndex(
            self, "VectorIndex",
            vector_bucket_name=vbucket.vector_bucket_name,
            index_name="policy-index",
            data_type="float32",
            dimension=EMBED_DIM,
            distance_metric="cosine",
            # Bedrock stores chunk text + metadata here; they must not count toward the filterable metadata limit.
            metadata_configuration=s3v.CfnIndex.MetadataConfigurationProperty(
                non_filterable_metadata_keys=["AMAZON_BEDROCK_TEXT", "AMAZON_BEDROCK_METADATA"]),
        )
        index.add_dependency(vbucket)
        index.apply_removal_policy(destroy)

        kb_role = iam.Role(self, "KbRole", assumed_by=iam.ServicePrincipal(
            "bedrock.amazonaws.com",
            conditions={"StringEquals": {"aws:SourceAccount": self.account}},
        ))
        kb_role.add_to_policy(iam.PolicyStatement(
            actions=["bedrock:InvokeModel"],
            resources=[f"arn:aws:bedrock:{self.region}::foundation-model/{EMBED_MODEL}"]))
        docs.grant_read(kb_role)
        kb_role.add_to_policy(iam.PolicyStatement(
            actions=["s3vectors:PutVectors", "s3vectors:GetVectors", "s3vectors:DeleteVectors",
                     "s3vectors:QueryVectors", "s3vectors:GetIndex", "s3vectors:ListVectors"],
            resources=[index.attr_index_arn]))

        self.kb = bedrock.CfnKnowledgeBase(
            self, "PolicyKb",
            name=f"{s.prefix}-demo-policy-kb",
            role_arn=kb_role.role_arn,
            knowledge_base_configuration=bedrock.CfnKnowledgeBase.KnowledgeBaseConfigurationProperty(
                type="VECTOR",
                vector_knowledge_base_configuration=bedrock.CfnKnowledgeBase.VectorKnowledgeBaseConfigurationProperty(
                    embedding_model_arn=f"arn:aws:bedrock:{self.region}::foundation-model/{EMBED_MODEL}",
                    embedding_model_configuration=bedrock.CfnKnowledgeBase.EmbeddingModelConfigurationProperty(
                        bedrock_embedding_model_configuration=bedrock.CfnKnowledgeBase.BedrockEmbeddingModelConfigurationProperty(
                            dimensions=EMBED_DIM)),
                ),
            ),
            storage_configuration=bedrock.CfnKnowledgeBase.StorageConfigurationProperty(
                type="S3_VECTORS",
                s3_vectors_configuration=bedrock.CfnKnowledgeBase.S3VectorsConfigurationProperty(index_arn=index.attr_index_arn),
            ),
        )
        self.kb.node.add_dependency(kb_role)
        self.data_source = bedrock.CfnDataSource(
            self, "PolicyDocsSource",
            name="policy-docs",
            knowledge_base_id=self.kb.attr_knowledge_base_id,
            data_deletion_policy="DELETE",
            data_source_configuration=bedrock.CfnDataSource.DataSourceConfigurationProperty(
                type="S3",
                s3_configuration=bedrock.CfnDataSource.S3DataSourceConfigurationProperty(
                    bucket_arn=docs.bucket_arn, inclusion_prefixes=["kb/"]),
            ),
            vector_ingestion_configuration=bedrock.CfnDataSource.VectorIngestionConfigurationProperty(
                chunking_configuration=bedrock.CfnDataSource.ChunkingConfigurationProperty(
                    chunking_strategy="FIXED_SIZE",
                    fixed_size_chunking_configuration=bedrock.CfnDataSource.FixedSizeChunkingConfigurationProperty(
                        max_tokens=300, overlap_percentage=15),
                )),
        )

        cdk.CfnOutput(self, "OrdersTableName", value=self.orders.table_name)
        cdk.CfnOutput(self, "RefundsTableName", value=self.refunds.table_name)
        cdk.CfnOutput(self, "KbId", value=self.kb.attr_knowledge_base_id)
        cdk.CfnOutput(self, "DataSourceId", value=self.data_source.attr_data_source_id)
