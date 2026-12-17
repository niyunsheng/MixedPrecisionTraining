import { mkdir, writeFile } from 'node:fs/promises';
import { buildPage } from './page.js';

export const html = await buildPage();
await mkdir('site', { recursive: true });
await writeFile('site/index.html', html);
