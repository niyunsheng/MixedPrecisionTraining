import { createServer } from 'node:http';
import { html } from './build.js';

const port = Number(process.env.PORT || 5192);
createServer((request, response) => {
  const path = request.url.split('?')[0];
  if (!['/', '/index.html', '/MixedPrecisionTraining/', '/MixedPrecisionTraining/index.html'].includes(path)) {
    response.writeHead(404).end();
    return;
  }
  response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
  response.end(html);
}).listen(port, '127.0.0.1', () => console.log(`Preview at http://127.0.0.1:${port}/`));
