import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource-variable/manrope';
import '@fontsource/ibm-plex-mono/400.css';
import { App } from './workbench';
import './workbench.css';

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>);