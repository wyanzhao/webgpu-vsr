// Only an extension frame can redeem a one-time ticket issued to a content script.
// Never accept a socket address, token or command from the embedding page.
window.addEventListener('message', async event => {
  if (event.source !== parent || event.ports.length !== 1 || typeof event.data !== 'string' || event.data.length !== 36) return;
  const ch = event.ports[0]!;
  const endpoint = await chrome.runtime.sendMessage({ type: 'CLAIM_VSR_SESSION', ticket: event.data });
  if (!endpoint?.token || !Number.isInteger(endpoint?.port)) return;
  let ready = 0;
  const sockets = [0,1,2].map(slot => {
    const ws = new WebSocket(`ws://127.0.0.1:${endpoint.port}/`);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => ws.send(endpoint.token);
    ws.onclose = ws.onerror = () => ch.postMessage(null);
    ws.onmessage = e => {
      if (e.data.byteLength !== 1 || new Uint8Array(e.data)[0] !== 1) { ws.close(); return; }
      ws.onmessage = ({data}) => ch.postMessage({slot, data}, [data]);
      if (++ready === 3) ch.postMessage('ready');
    };
    return ws;
  });
  ch.onmessage = ({data}) => {
    const socket = sockets[data.slot];
    if (socket?.readyState === WebSocket.OPEN && data.input instanceof ArrayBuffer) socket.send(data.input);
    else ch.postMessage(null);
  };
});
