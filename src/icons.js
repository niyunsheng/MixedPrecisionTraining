const paths = {
  matrix: '<rect x="3" y="3" width="18" height="18" rx="3"/><path d="M3 9h18M3 15h18M9 3v18M15 3v18"/>',
  code: '<path d="m7 6-6 6 6 6m10-12 6 6-6 6M14 3l-4 18"/>',
  copy: '<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M16 5V4a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h1"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M3 16v3a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-3"/>',
  training: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/><path d="M14 6.5h2a2 2 0 0 1 2 2V10M10 17.5H8a2 2 0 0 1-2-2V14"/>',
  link: '<path d="m9 15 6-6m-5 9-1 1a4.9 4.9 0 0 1-7-7l4-4a4.9 4.9 0 0 1 7 0m1-2 1-1a4.9 4.9 0 0 1 7 7l-4 4a4.9 4.9 0 0 1-7 0" transform="translate(1.2 1.2) scale(.9)"/>',
  check: '<path d="m4 12 5 5L20 6"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
  external: '<path d="M6 18 18 6M7 6h11v11"/>',
  expand: '<path d="M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5"/>',
  collapse: '<path d="M4 9h5V4m6 0v5h5M9 20v-5H4m16 0h-5v5"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4h-1m1-4h.01"/>',
  minus: '<path d="M5 12h14"/>',
  plus: '<path d="M5 12h14M12 5v14"/>',
};
export function icon(name, size = 18) {
  return `<svg width="${size}" height="${size}" aria-hidden="true" viewBox="0 0 24 24"
    fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">${paths[name]}</svg>`;
}
