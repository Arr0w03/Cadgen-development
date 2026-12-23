/* Clerk authentication for the landing page and the workspace.
 *
 * The publishable key is public by design: Clerk expects it in browser
 * code. The secret key (CLERK_SECRET_KEY) belongs on the server only and
 * must never appear in this file or anywhere under web/.
 */
(() => {
  const PUBLISHABLE_KEY = 'pk_test_cHJvLXJlaW5kZWVyLTM2MzEuY2xlcmsuYWNjb3VudHMuZGV2JA';
  const WORKSPACE_URL = '/app';
  const LOAD_TIMEOUT_MS = 15000;

  // The Frontend API host is encoded in the key: pk_<env>_<base64(host$)>.
  const frontendApi = atob(PUBLISHABLE_KEY.split('_')[2]).replace(/\$$/, '');

  const appearance = {
    variables: {
      colorPrimary: '#ececec',
      colorTextOnPrimaryBackground: '#0d0d0d',
      colorBackground: '#2f2f2f',
      colorInputBackground: '#212121',
      colorInputText: '#ececec',
      colorText: '#ececec',
      colorTextSecondary: '#b4b4b4',
      colorNeutral: '#ececec',
      colorDanger: '#f19b93',
      colorSuccess: '#8fd19e',
      fontFamily: 'Inter, ui-sans-serif, system-ui, sans-serif',
      borderRadius: '10px'
    }
  };

  let clerkPromise = null;
  function load() {
    if (clerkPromise) return clerkPromise;
    clerkPromise = new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('Sign-in service timed out')), LOAD_TIMEOUT_MS);
      const script = document.createElement('script');
      script.src = `https://${frontendApi}/npm/@clerk/clerk-js@5/dist/clerk.browser.js`;
      script.async = true;
      script.crossOrigin = 'anonymous';
      script.dataset.clerkPublishableKey = PUBLISHABLE_KEY;
      script.onerror = () => { clearTimeout(timer); reject(new Error('Sign-in service unavailable')); };
      script.onload = async () => {
        try {
          await window.Clerk.load({ appearance });
          clearTimeout(timer);
          resolve(window.Clerk);
        } catch (error) { clearTimeout(timer); reject(error); }
      };
      document.head.appendChild(script);
    });
    // Let a later attempt retry after a failure.
    clerkPromise.catch(() => { clerkPromise = null; });
    return clerkPromise;
  }

  /* Landing page: every link to the workspace asks for sign-in first. */
  async function openWorkspace() {
    let clerk;
    try { clerk = await load(); }
    catch (_) { location.assign(WORKSPACE_URL); return; } // the workspace shows the error
    if (clerk.user) location.assign(WORKSPACE_URL);
    else clerk.openSignIn({ forceRedirectUrl: WORKSPACE_URL, signUpForceRedirectUrl: WORKSPACE_URL });
  }

  function protectWorkspaceLinks() {
    document.addEventListener('click', event => {
      const link = event.target.closest('a[href="/app"]');
      if (!link || event.defaultPrevented || event.button !== 0) return;
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return; // new tab still lands on the gate
      event.preventDefault();
      openWorkspace();
    });
    // Warm up Clerk so the first click opens sign-in without a delay.
    const warm = () => load().catch(() => {});
    if ('requestIdleCallback' in window) requestIdleCallback(warm, { timeout: 2500 });
    else setTimeout(warm, 1200);
  }

  /* Workspace: nothing renders, and no workspace code runs, until the
   * visitor is signed in. onReady runs once with the loaded Clerk instance. */
  async function guardWorkspace({ onReady }) {
    const gate = document.getElementById('authGate');
    const frame = document.getElementById('workspaceUI');
    const status = document.getElementById('authStatus');
    const signInMount = document.getElementById('signIn');
    const retry = document.getElementById('authRetry');
    let started = false, mounted = false;

    // Gate states: loading (spinner only) -> signing-in (Clerk form) or failed.
    const setState = (state, text) => {
      gate.classList.remove('loading', 'signing-in', 'failed');
      gate.classList.add(state);
      status.textContent = text;
      retry.hidden = state !== 'failed';
    };
    retry.onclick = () => location.reload();

    let clerk;
    try { clerk = await load(); }
    catch (_) {
      setState('failed', "We couldn't reach the sign-in service. Check your connection and try again.");
      return;
    }

    const update = () => {
      if (clerk.user) {
        if (mounted) { clerk.unmountSignIn(signInMount); mounted = false; }
        renderProfile(clerk);
        if (started) return;
        started = true;
        gate.hidden = true;
        frame.hidden = false;
        onReady(clerk);
      } else if (started) {
        // Signed out in this or another tab: drop the workspace entirely.
        location.replace('/');
      } else if (!mounted) {
        setState('signing-in', 'Use your account to open the workspace.');
        clerk.mountSignIn(signInMount, {
          routing: 'hash',
          forceRedirectUrl: WORKSPACE_URL + location.search,
          signUpForceRedirectUrl: WORKSPACE_URL + location.search
        });
        mounted = true;
      }
    };
    clerk.addListener(update);
    update();
  }

  function initials(name) {
    return name.split(/[\s@._-]+/).filter(Boolean).slice(0, 2).map(part => part[0].toUpperCase()).join('') || '?';
  }

  function renderProfile(clerk) {
    const user = clerk.user;
    const button = document.getElementById('profileButton');
    if (!user || !button) return;
    const email = user.primaryEmailAddress ? user.primaryEmailAddress.emailAddress : '';
    const name = user.fullName || user.username || email || 'Signed in';
    document.getElementById('profileName').textContent = name;
    document.getElementById('profileEmail').textContent = email && email !== name ? email : 'Personal account';
    const avatar = document.getElementById('profileAvatar');
    avatar.textContent = '';
    if (user.hasImage && user.imageUrl) {
      const img = document.createElement('img');
      img.src = user.imageUrl; img.alt = ''; img.width = 32; img.height = 32;
      avatar.appendChild(img);
    } else {
      avatar.textContent = initials(name);
    }
    button.setAttribute('aria-label', `Account: ${name}`);
    wireProfileMenu(clerk);
  }

  let menuWired = false;
  function wireProfileMenu(clerk) {
    if (menuWired) return;
    menuWired = true;
    const button = document.getElementById('profileButton');
    const menu = document.getElementById('profileMenu');
    const items = () => [...menu.querySelectorAll('[role="menuitem"]')];
    const setOpen = (open, focusButton = false) => {
      menu.hidden = !open;
      button.setAttribute('aria-expanded', String(open));
      if (open) items()[0]?.focus();
      else if (focusButton) button.focus();
    };
    button.onclick = () => setOpen(menu.hidden);
    menu.addEventListener('keydown', event => {
      const list = items(), index = list.indexOf(document.activeElement);
      if (event.key === 'Escape') { event.preventDefault(); setOpen(false, true); }
      else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault();
        list[(index + (event.key === 'ArrowDown' ? 1 : -1) + list.length) % list.length].focus();
      } else if (event.key === 'Tab') setOpen(false);
    });
    document.addEventListener('pointerdown', event => {
      if (!menu.hidden && !menu.contains(event.target) && !button.contains(event.target)) setOpen(false);
    });
    document.getElementById('signOut').onclick = async () => {
      setOpen(false);
      await clerk.signOut({ redirectUrl: '/' });
    };
  }

  window.CadgenAuth = { load, openWorkspace, protectWorkspaceLinks, guardWorkspace };
})();
