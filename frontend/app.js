/**
 * Aura Frontend
 * - Connects to the Aura FastAPI backend
 * - Sends chat messages (SSE streaming with fallback)
 * - Manages session context on the server via session_id
 */

(() => {
  'use strict';

  // ---------- State ----------
  const state = {
    backendUrl: loadBackendUrl(),
    sessionId: makeSessionId(),
    messages: [], // { role: 'user'|'assistant', content: string }
    isGenerating: false,
    isConnected: false,
    abortController: null,
    health: null,
  };

  // ---------- Elements ----------
  const el = {
    backendUrl: document.getElementById('backendUrl'),
    connectBtn: document.getElementById('connectBtn'),
    statusPill: document.getElementById('statusPill'),
    statusDot: document.getElementById('statusDot'),
    statusText: document.getElementById('statusText'),
    connMeta: document.getElementById('connMeta'),
    modelBadgeText: document.getElementById('modelBadgeText'),
    topbarSub: document.getElementById('topbarSub'),
    messages: document.getElementById('messages'),
    welcome: document.getElementById('welcome'),
    suggestions: document.getElementById('suggestions'),
    promptInput: document.getElementById('promptInput'),
    sendBtn: document.getElementById('sendBtn'),
    newChatBtn: document.getElementById('newChatBtn'),
    mobileMenuBtn: document.getElementById('mobileMenuBtn'),
    sidebar: document.querySelector('.sidebar'),
  };

  // ---------- Init ----------
  function init() {
    // Mobile overlay
    const overlay = document.createElement('div');
    overlay.className = 'mobile-overlay';
    overlay.id = 'mobileOverlay';
    document.body.appendChild(overlay);
    el.overlay = overlay;

    el.backendUrl.value = state.backendUrl;

    el.backendUrl.addEventListener('change', onBackendUrlChange);
    el.backendUrl.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        onBackendUrlChange();
        connect();
      }
    });
    el.connectBtn.addEventListener('click', connect);
    el.sendBtn.addEventListener('click', onSendClick);
    el.newChatBtn.addEventListener('click', newChat);
    el.mobileMenuBtn.addEventListener('click', openSidebar);
    el.overlay.addEventListener('click', closeSidebar);

    el.promptInput.addEventListener('input', autoResizeTextarea);
    el.promptInput.addEventListener('keydown', onInputKeydown);

    el.suggestions.addEventListener('click', onSuggestionClick);

    // Auto-connect on load
    connect();
    autoResizeTextarea();
  }

  // ---------- Backend URL ----------
  function defaultBackendUrl() {
    // When served from the same origin as the API (e.g. Vercel deployment or local dev),
    // use same origin. Otherwise fall back to localhost:8000.
    const origin = window.location.origin;
    if (origin && origin !== 'null' && !origin.startsWith('file://')) {
      // If we're on localhost dev port (like vite) or a real host, same-origin is a good default.
      // For the case where frontend is opened as a static file, fall back to localhost:8000.
      // Heuristic: if port is 8000 or we're on https, use same origin.
      const u = new URL(origin);
      if (u.port === '8000' || u.protocol === 'https:' || (u.hostname !== 'localhost' && u.hostname !== '127.0.0.1')) {
        return origin;
      }
      // On localhost:3000 etc, backend is probably on 8000
      if (u.hostname === 'localhost' || u.hostname === '127.0.0.1') {
        return origin;
      }
    }
    return 'http://localhost:8000';
  }

  function loadBackendUrl() {
    try {
      const saved = localStorage.getItem('aura_backend_url');
      if (saved) {
        // Ignore stale localhost URLs when the page itself is served from a public origin.
        const pageHost = window.location.hostname;
        const isPageLocal = pageHost === 'localhost' || pageHost === '127.0.0.1' || pageHost === '';
        let savedHost = '';
        try { savedHost = new URL(saved).hostname; } catch (_) {}
        const isSavedLocal = savedHost === 'localhost' || savedHost === '127.0.0.1';
        if (isSavedLocal && !isPageLocal) {
          return defaultBackendUrl();
        }
        return saved;
      }
    } catch (_) { /* ignore */ }
    return defaultBackendUrl();
  }

  function saveBackendUrl(url) {
    try { localStorage.setItem('aura_backend_url', url); } catch (_) { /* ignore */ }
  }

  function normalizeUrl(url) {
    let u = (url || '').trim();
    if (!u) return defaultBackendUrl();
    // Add scheme if missing
    if (!/^https?:\/\//i.test(u)) {
      u = 'http://' + u;
    }
    // Remove trailing slash
    u = u.replace(/\/+$/, '');
    return u;
  }

  function onBackendUrlChange() {
    const normalized = normalizeUrl(el.backendUrl.value);
    el.backendUrl.value = normalized;
    state.backendUrl = normalized;
    saveBackendUrl(normalized);
  }

  // ---------- Connection ----------
  async function connect() {
    onBackendUrlChange();
    setStatus('loading', 'Connecting...');
    el.connMeta.textContent = 'Checking backend health...';
    el.connMeta.classList.remove('error');

    try {
      const res = await fetch(state.backendUrl + '/health', {
        method: 'GET',
        headers: { 'Accept': 'application/json' },
      });
      if (!res.ok) {
        throw new Error('Health check failed (' + res.status + ')');
      }
      const data = await res.json();
      state.health = data;
      state.isConnected = true;

      const modelName = (data.model_id || 'unknown').split('/').pop();
      el.modelBadgeText.textContent = modelName.toLowerCase();

      if (data.demo_mode) {
        setStatus('ok', 'Connected (demo mode)');
        el.connMeta.textContent = 'Backend is reachable in demo mode. Responses are mock responses — deploy on a GPU with DEMO_MODE=false for real Qwen2.5 inference.';
        el.topbarSub.textContent = 'Connected to Aura backend (demo mode). Switch to a GPU deployment for real inference.';
      } else if (data.model_loaded) {
        setStatus('ok', 'Connected');
        el.connMeta.textContent = 'Model: ' + data.model_id + ' · Device: ' + (data.device || 'unknown') + ' · Quantization: ' + (data.quantization || 'n/a');
        el.topbarSub.textContent = 'Chatting with ' + data.model_id + ' running on your backend.';
      } else {
        setStatus('loading', 'Backend reachable (model not loaded)');
        el.connMeta.textContent = 'The backend is up but the model is not loaded. Check server logs.';
        el.topbarSub.textContent = 'Backend reachable, but model is not loaded yet.';
      }
    } catch (err) {
      state.isConnected = false;
      state.health = null;
      setStatus('error', 'Disconnected');
      el.connMeta.textContent = 'Could not reach the backend at ' + state.backendUrl + '. Make sure the Aura server is running (and CORS allows this origin).';
      el.connMeta.classList.add('error');
      el.topbarSub.textContent = 'Chat with your self-hosted Qwen2.5-1.5B-Instruct model.';
    }
  }

  function setStatus(kind, text) {
    el.statusPill.className = 'status-pill ' + (kind === 'ok' ? 'is-ok' : kind === 'error' ? 'is-error' : kind === 'loading' ? 'is-loading' : '');
    el.statusText.textContent = text;
  }

  // ---------- Chat ----------
  function onSuggestionClick(e) {
    const btn = e.target.closest('[data-prompt]');
    if (!btn) return;
    const prompt = btn.getAttribute('data-prompt') || '';
    if (!prompt) return;
    el.promptInput.value = prompt;
    autoResizeTextarea();
    sendMessage(prompt);
  }

  function onSendClick() {
    if (state.isGenerating) {
      stopGeneration();
      return;
    }
    const text = el.promptInput.value.trim();
    if (!text) return;
    sendMessage(text);
  }

  function onInputKeydown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (state.isGenerating) return;
      const text = el.promptInput.value.trim();
      if (!text) return;
      sendMessage(text);
    }
  }

  function autoResizeTextarea() {
    const ta = el.promptInput;
    ta.style.height = 'auto';
    const max = 200;
    const next = Math.min(ta.scrollHeight, max);
    ta.style.height = next + 'px';
    ta.style.overflowY = ta.scrollHeight > max ? 'auto' : 'hidden';
  }

  function newChat() {
    if (state.isGenerating) {
      stopGeneration();
    }
    state.sessionId = makeSessionId();
    state.messages = [];
    el.messages.innerHTML = '';
    el.messages.appendChild(el.welcome);
    el.welcome.style.display = '';
    el.promptInput.value = '';
    autoResizeTextarea();
    closeSidebar();
    el.promptInput.focus();
  }

  async function sendMessage(text) {
    if (state.isGenerating) return;

    // Hide welcome
    el.welcome.style.display = 'none';

    // Ensure thread container
    let thread = el.messages.querySelector('.thread');
    if (!thread) {
      thread = document.createElement('div');
      thread.className = 'thread';
      el.messages.appendChild(thread);
    }

    // Add user message
    state.messages.push({ role: 'user', content: text });
    appendMessage(thread, 'user', text);

    // Clear input
    el.promptInput.value = '';
    autoResizeTextarea();

    // Create assistant placeholder
    const assistantMsg = { role: 'assistant', content: '' };
    state.messages.push(assistantMsg);
    const bubbleEl = appendMessage(thread, 'assistant', '', { streaming: true });
    const contentEl = bubbleEl.querySelector('.bubble-content');

    // Set generating state
    state.isGenerating = true;
    updateSendButton();
    scrollToBottom();

    const controller = new AbortController();
    state.abortController = controller;

    try {
      await streamChat(text, {
        onToken: (token) => {
          assistantMsg.content += token;
          contentEl.innerHTML = renderMarkdown(assistantMsg.content);
          scrollToBottom();
        },
        onDone: (fullText) => {
          if (fullText) {
            assistantMsg.content = fullText;
            contentEl.innerHTML = renderMarkdown(assistantMsg.content);
          }
        },
        signal: controller.signal,
      });
    } catch (err) {
      if (err.name === 'AbortError') {
        if (!assistantMsg.content) {
          assistantMsg.content = '[Generation stopped]';
          contentEl.innerHTML = renderMarkdown(assistantMsg.content);
        } else {
          contentEl.innerHTML = renderMarkdown(assistantMsg.content + '\n\n_[Generation stopped]_');
        }
      } else {
        const msg = friendlyError(err);
        assistantMsg.content = msg;
        contentEl.innerHTML = '<p>' + escapeHtml(msg) + '</p>';
        contentEl.parentElement.classList.add('bubble-error');
      }
    } finally {
      state.isGenerating = false;
      state.abortController = null;
      updateSendButton();
      // Remove typing indicator if still present
      const typing = contentEl.querySelector('.typing');
      if (typing) typing.remove();
      // If empty, show a fallback
      if (!assistantMsg.content.trim()) {
        assistantMsg.content = '(No response received.)';
        contentEl.innerHTML = '<p class="muted">(No response received.)</p>';
      }
      scrollToBottom();
    }
  }

  async function streamChat(userText, { onToken, onDone, signal }) {
    const url = state.backendUrl + '/api/v1/chat/stream';
    const payload = {
      session_id: state.sessionId,
      messages: [{ role: 'user', content: userText }],
      stream: true,
    };

    let response;
    try {
      response = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
        body: JSON.stringify(payload),
        signal,
      });
    } catch (networkErr) {
      // Network failure (CORS, connection refused, etc.) — fall back to non-streaming.
      if (signal.aborted) throw networkErr;
      return await nonStreamingChat(userText, { onToken, onDone, signal });
    }

    if (!response.ok) {
      // Try to read error body
      let detail = 'Request failed (' + response.status + ')';
      try {
        const errBody = await response.json();
        detail = errBody.detail || errBody.error || detail;
      } catch (_) { /* ignore */ }
      // If streaming endpoint not found, fall back to non-streaming
      if (response.status === 404 || response.status === 405) {
        return await nonStreamingChat(userText, { onToken, onDone, signal });
      }
      throw new Error(detail);
    }

    const contentType = response.headers.get('content-type') || '';
    if (!contentType.includes('text/event-stream')) {
      // Maybe the server returned JSON (non-streaming fallback)
      const data = await response.json();
      const text = data?.message?.content || '';
      if (text) {
        onToken(text);
        onDone(text);
      }
      return;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let fullText = '';
    let gotDone = false;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      // Parse SSE events. Events are separated by double newlines.
      let idx;
      while ((idx = buffer.indexOf('\n\n')) !== -1) {
        const rawEvent = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        const parsed = parseSSEEvent(rawEvent);
        if (!parsed) continue;

        if (parsed.event === 'token') {
          try {
            const data = JSON.parse(parsed.data);
            const delta = data?.delta?.content || '';
            if (delta) {
              fullText += delta;
              onToken(delta);
            }
          } catch (_) { /* ignore */ }
        } else if (parsed.event === 'done') {
          gotDone = true;
          try {
            const data = JSON.parse(parsed.data);
            const finalText = data?.message?.content || fullText;
            fullText = finalText;
            onDone(finalText);
          } catch (_) {
            onDone(fullText);
          }
        } else if (parsed.event === 'error') {
          try {
            const data = JSON.parse(parsed.data);
            throw new Error(data.error || 'Stream error');
          } catch (e) {
            if (e instanceof SyntaxError) throw new Error('Stream error');
            throw e;
          }
        }
        // meta event ignored
      }
    }

    if (!gotDone && fullText) {
      onDone(fullText);
    }
  }

  async function nonStreamingChat(userText, { onToken, onDone, signal }) {
    const url = state.backendUrl + '/api/v1/chat';
    const payload = {
      session_id: state.sessionId,
      messages: [{ role: 'user', content: userText }],
      stream: false,
    };
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok) {
      let detail = 'Request failed (' + res.status + ')';
      try {
        const errBody = await res.json();
        detail = errBody.detail || errBody.error || detail;
      } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    const data = await res.json();
    const text = data?.message?.content || '';
    if (text) {
      onToken(text);
      onDone(text);
    } else {
      throw new Error('Empty response from backend.');
    }
  }

  function parseSSEEvent(raw) {
    // raw is like "event: token\ndata: {...}"
    const lines = raw.split('\n');
    let event = 'message';
    const dataLines = [];
    for (const line of lines) {
      if (line.startsWith('event:')) {
        event = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      } else if (line.startsWith(':')) {
        // comment, ignore
      }
    }
    if (dataLines.length === 0) return null;
    return { event, data: dataLines.join('\n') };
  }

  function stopGeneration() {
    if (state.abortController) {
      state.abortController.abort();
    }
  }

  function updateSendButton() {
    if (state.isGenerating) {
      el.sendBtn.classList.add('is-stop');
      el.sendBtn.setAttribute('aria-label', 'Stop generation');
      el.sendBtn.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="1.5"/></svg>';
    } else {
      el.sendBtn.classList.remove('is-stop');
      el.sendBtn.setAttribute('aria-label', 'Send message');
      el.sendBtn.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 19V5M12 5l-6 6M12 5l6 6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    }
  }

  function friendlyError(err) {
    const msg = (err && err.message) ? err.message : String(err);
    if (msg.includes('Failed to fetch') || msg.includes('NetworkError') || msg.includes('Load failed')) {
      return 'Could not reach the Aura backend at ' + state.backendUrl + '. Is the server running? If it is, check that CORS_ORIGINS allows this page\'s origin.';
    }
    return msg;
  }

  // ---------- Rendering ----------
  function appendMessage(thread, role, content, opts) {
    const wrap = document.createElement('div');
    wrap.className = 'message message-' + role;

    const meta = document.createElement('div');
    meta.className = 'message-meta';
    meta.textContent = role === 'user' ? 'You' : 'Aura';

    const bubble = document.createElement('div');
    bubble.className = 'bubble';

    const contentEl = document.createElement('div');
    contentEl.className = 'bubble-content';

    if (opts && opts.streaming && !content) {
      contentEl.innerHTML = '<div class="typing" aria-label="Generating"><span></span><span></span><span></span></div>';
    } else {
      contentEl.innerHTML = renderMarkdown(content);
    }

    bubble.appendChild(contentEl);
    wrap.appendChild(meta);
    wrap.appendChild(bubble);
    thread.appendChild(wrap);
    return wrap;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  /**
   * Minimal, safe markdown-ish renderer.
   * Supports: fenced code blocks, inline code, bold, paragraphs, unordered/ordered lists.
   * All HTML is escaped first.
   */
  function renderMarkdown(text) {
    if (text == null) return '';
    const raw = String(text).replace(/\r\n/g, '\n');

    // Extract fenced code blocks first.
    const codeBlocks = [];
    let placeholder = raw.replace(/```([\w-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push({ lang: (lang || '').trim(), code: code });
      return '\n\n@@CODEBLOCK_' + idx + '@@\n\n';
    });

    // Escape the rest
    let html = escapeHtml(placeholder);

    // Inline code
    html = html.replace(/`([^`\n]+)`/g, '<code>$1</code>');

    // Bold
    html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

    // Lists and paragraphs
    html = renderBlocks(html);

    // Restore code blocks
    html = html.replace(/@@CODEBLOCK_(\d+)@@/g, (_, idx) => {
      const block = codeBlocks[Number(idx)];
      const langClass = block.lang ? ' class="lang-' + escapeHtml(block.lang) + '"' : '';
      // Trim a single trailing newline for nicer display
      let code = block.code;
      if (code.endsWith('\n')) code = code.slice(0, -1);
      return '<pre><code' + langClass + '>' + escapeHtml(code) + '</code></pre>';
    });

    return html;
  }

  function renderBlocks(escapedText) {
    // Split into blocks by double newlines
    const blocks = escapedText.split(/\n{2,}/);
    const out = [];

    for (let block of blocks) {
      block = block.trim();
      if (!block) continue;

      // Unordered list
      if (/^[-*]\s+/.test(block)) {
        const items = block.split('\n').map(line => {
          const m = line.match(/^[-*]\s+(.*)$/);
          return m ? '<li>' + m[1] + '</li>' : '<li>' + line + '</li>';
        });
        out.push('<ul>' + items.join('') + '</ul>');
        continue;
      }

      // Ordered list
      if (/^\d+\.\s+/.test(block)) {
        const items = block.split('\n').map(line => {
          const m = line.match(/^\d+\.\s+(.*)$/);
          return m ? '<li>' + m[1] + '</li>' : '<li>' + line + '</li>';
        });
        out.push('<ol>' + items.join('') + '</ol>');
        continue;
      }

      // Paragraph (preserve single line breaks as <br>)
      const lines = block.split('\n').map(l => l.trimEnd());
      out.push('<p>' + lines.join('<br>') + '</p>');
    }

    return out.join('\n');
  }

  function scrollToBottom() {
    const container = el.messages;
    // Smooth-ish scroll to bottom
    requestAnimationFrame(() => {
      container.scrollTop = container.scrollHeight;
    });
  }

  // ---------- Sidebar (mobile) ----------
  function openSidebar() {
    el.sidebar.classList.add('is-open');
    el.overlay.classList.add('is-open');
  }

  function closeSidebar() {
    el.sidebar.classList.remove('is-open');
    el.overlay.classList.remove('is-open');
  }

  // ---------- Utils ----------
  function makeSessionId() {
    // Simple unique session id for conversation context
    const rand = Math.random().toString(36).slice(2, 10);
    const ts = Date.now().toString(36);
    return 'sess_' + ts + '_' + rand;
  }

  // ---------- Start ----------
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
