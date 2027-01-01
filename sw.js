// FakeBreak service worker: lets the installed app open even on a weak connection, and receives
// files shared to it from other apps (Android "Share" → FakeBreak).
// Network first (so updates arrive right away), falling back to the last copy we saw.
// Model files are left alone: the app caches those itself.
const SHELL = 'fakebreak-shell-v3';
const SHARE = 'fakebreak-share';

self.addEventListener('install', event => {
  event.waitUntil(caches.open(SHELL).then(cache => cache.addAll(['./', 'pella.js', 'pixels.js', 'icon-192.png'])));
  self.skipWaiting();
});

self.addEventListener('activate', event => {
  event.waitUntil(self.clients.claim());
});

// Share target: keep the shared file (or text) for the page, then open the app on it.
async function receiveShare(request) {
  const form = await request.formData();
  const cache = await caches.open(SHARE);
  await cache.delete('file');
  await cache.delete('text');
  const file = form.get('media');
  // Any website can send a form here, so take only media, and never keep it under a type the browser would run.
  const media = file && (/^(image|video|audio)\//.test(file.type) || /\.(opus|ogg|m4a|mp3|wav|aac)$/i.test(file.name || ''));
  if (media && file.size && file.size < 1024 * 1024 * 1024) {
    await cache.put('file', new Response(file, {
      headers: { 'Content-Type': 'application/octet-stream', 'X-File-Type': file.type.replace(/[^\w/.+-]/g, ''), 'X-File-Name': encodeURIComponent(file.name || 'shared') }
    }));
  }
  const text = [form.get('title'), form.get('text'), form.get('url')].filter(Boolean).join('\n');
  if (text) await cache.put('text', new Response(text));
  return Response.redirect('./?shared=1', 303);
}

// These two headers let the page use several processor cores (engine-worker.js). GitHub Pages can't send them,
// so they are added here.
function isolate(res) {
  if (!res || !res.body || res.type === 'opaque' || res.type === 'opaqueredirect') return res;
  const headers = new Headers(res.headers);
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
}

self.addEventListener('fetch', event => {
  const url = new URL(event.request.url);
  if (event.request.method === 'POST' && url.searchParams.has('share-target')) {
    event.respondWith(receiveShare(event.request));
    return;
  }
  if (event.request.method !== 'GET' || url.origin !== location.origin || url.pathname.includes('/voice-model/')) return;
  event.respondWith(
    fetch(event.request)
      .then(res => {
        if (res.ok) {
          const copy = res.clone();
          caches.open(SHELL).then(cache => cache.put(event.request, copy));
        }
        return isolate(res);
      })
      .catch(() => caches.open(SHELL).then(cache => cache.match(event.request)).then(isolate))
  );
});

// "Your check is ready": bring the app back to the screen.
self.addEventListener('notificationclick', event => {
  event.notification.close();
  event.waitUntil(self.clients.matchAll({ type: 'window' }).then(pages => pages.length ? pages[0].focus() : self.clients.openWindow('./')));
});
