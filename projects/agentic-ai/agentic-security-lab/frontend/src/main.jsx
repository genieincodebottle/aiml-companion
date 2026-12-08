// The browser entry point. index.html loads this file, and it mounts <App> into the #root
// element. StrictMode runs effects twice in development only, which surfaces effects that
// forget to clean up. The console is a plain single-page app with no router or global store.
import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App.jsx';
import './styles.css';

createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
