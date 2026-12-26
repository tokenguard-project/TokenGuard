const fs = require('fs');
const svg = fs.readFileSync('assets/icon.svg');
const dataUrl = `data:image/svg+xml;base64,${svg.toString('base64')}`;
const html = `<!doctype html><html><body style="margin:0"><img src="${dataUrl}" width="256" height="256"></body></html>`;
fs.writeFileSync('assets/icon-render.html', html);
