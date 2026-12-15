// ReflectAR site behaviour. No tracking, no third-party scripts.

// Funding display. Leave goal as null to hide the progress bar until a real campaign is live.
const CAMPAIGN = {
  goal: null,   // e.g. 3000 (US dollars)
  raised: 0,
  backers: 0,
};

// Payment hook. Connect a provider here later (Stripe Checkout, PayPal, GoFundMe link...).
// Return true if the visitor was sent to a real checkout; false shows the "not open yet" notice.
async function startCheckout(/* { amount, name, email, anonymous } */) {
  return false;
}

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ---------- mirror demo ---------- */
(function mirror() {
  const svg = document.querySelector('.mirror__svg');
  if (!svg) return;
  const figure = svg.querySelector('#figure');
  const sway = svg.querySelector('.garment__sway');
  const sleeve = svg.querySelector('.sleeve-fill');
  const scan = document.querySelector('.mirror__scan');
  const chips = [...document.querySelectorAll('.chip')];
  const garments = [...svg.querySelectorAll('[data-g]')];

  // Long-sleeved garments continue over the raised forearm.
  const frontSleeve = {
    crew: '#6E747A',
    blouse: '#6A1A2B',
    flannel: 'url(#plaid)',
    bomber: '#3B4A30',
  };

  function select(id, animate = true) {
    chips.forEach(c => c.setAttribute('aria-checked', String(c.dataset.pick === id)));
    garments.forEach(g => g.classList.toggle('is-on', g.dataset.g === id));
    svg.classList.toggle('has-garment', id !== 'none');
    if (frontSleeve[id]) {
      sleeve.style.display = 'inline';
      sleeve.setAttribute('fill', frontSleeve[id]);
    } else {
      sleeve.style.display = 'none';
    }
    if (animate && !reduceMotion && id !== 'none') {
      scan.classList.remove('is-running');
      void scan.offsetWidth;
      scan.classList.add('is-running');
    }
  }

  chips.forEach((chip, i) => {
    chip.addEventListener('click', () => select(chip.dataset.pick));
    chip.addEventListener('keydown', e => {
      const dir = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (!dir) return;
      e.preventDefault();
      const next = chips[(i + dir + chips.length) % chips.length];
      next.focus();
      select(next.dataset.pick);
    });
  });
  // roving tabindex for the radio group
  const syncTab = () => chips.forEach(c => c.tabIndex = c.getAttribute('aria-checked') === 'true' ? 0 : -1);
  chips.forEach(c => c.addEventListener('click', syncTab));
  chips.forEach(c => c.addEventListener('keydown', () => requestAnimationFrame(syncTab)));

  select('flannel', false);
  syncTab();

  if (reduceMotion) return;

  // The figure leans toward the pointer; the garment's hem lags behind like cloth.
  let target = 0, current = 0, raf = null;
  function onMove(clientX) {
    const r = svg.getBoundingClientRect();
    const centre = r.left + r.width / 2;
    const span = Math.max(window.innerWidth / 2, 1);
    target = Math.max(-1, Math.min(1, (clientX - centre) / span));
    if (!raf) raf = requestAnimationFrame(tick);
  }
  function tick() {
    current += (target - current) * 0.12;
    figure.style.transform = `translateX(${current * 22}px) rotate(${current * 3.2}deg)`;
    sway.style.transform = `skewX(${-current * 4}deg)`;
    if (Math.abs(target - current) > 0.001) raf = requestAnimationFrame(tick);
    else raf = null;
  }
  window.addEventListener('pointermove', e => onMove(e.clientX), { passive: true });
  document.querySelector('.hero').addEventListener('pointerleave', () => { target = 0; if (!raf) raf = requestAnimationFrame(tick); });
})();

/* ---------- anatomy diagram ---------- */
(function anatomy() {
  const wrap = document.querySelector('.anatomy');
  if (!wrap) return;
  const buttons = [...wrap.querySelectorAll('.layer')];
  const parts = [...wrap.querySelectorAll('.an-part')];

  function focus(part) {
    wrap.classList.toggle('is-focused', Boolean(part));
    parts.forEach(p => p.classList.toggle('is-active', p.dataset.part === part));
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.part === part)));
  }
  let pinned = null;
  buttons.forEach(b => {
    b.addEventListener('click', () => { pinned = pinned === b.dataset.part ? null : b.dataset.part; focus(pinned); });
    b.addEventListener('mouseenter', () => focus(b.dataset.part));
    b.addEventListener('mouseleave', () => focus(pinned));
  });
})();

/* ---------- campaign progress ---------- */
(function progress() {
  if (!CAMPAIGN.goal) return;
  const box = document.getElementById('raised');
  const fill = document.getElementById('raised-fill');
  const text = document.getElementById('raised-text');
  const fmt = n => n.toLocaleString('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 });
  box.hidden = false;
  text.textContent = `${fmt(CAMPAIGN.raised)} of ${fmt(CAMPAIGN.goal)} from ${CAMPAIGN.backers} backer${CAMPAIGN.backers === 1 ? '' : 's'}`;
  requestAnimationFrame(() => { fill.style.width = Math.min(100, (CAMPAIGN.raised / CAMPAIGN.goal) * 100) + '%'; });
})();

/* ---------- pledge form ---------- */
(function pledge() {
  const form = document.getElementById('pledge');
  if (!form) return;
  const btn = document.getElementById('pledge-btn');
  const customWrap = document.getElementById('custom-wrap');
  const custom = document.getElementById('custom');
  const email = document.getElementById('email');
  const emailError = document.getElementById('email-error');
  const done = document.getElementById('pledge-done');

  function amount() {
    const v = form.elements.amount.value;
    if (v === 'custom') {
      const n = Math.round(Number(custom.value));
      return n > 0 ? n : null;
    }
    return Number(v);
  }
  function refresh() {
    const isCustom = form.elements.amount.value === 'custom';
    customWrap.hidden = !isCustom;
    const a = amount();
    btn.textContent = a ? `Pledge $${a.toLocaleString('en-US')}` : 'Pledge';
  }
  form.addEventListener('change', e => {
    refresh();
    if (e.target.name === 'amount' && e.target.value === 'custom') custom.focus();
  });
  custom.addEventListener('input', refresh);
  email.addEventListener('input', () => { email.removeAttribute('aria-invalid'); emailError.hidden = true; });

  form.addEventListener('submit', async e => {
    e.preventDefault();
    const a = amount();
    if (!a) { custom.focus(); return; }
    if (!email.value || !email.checkValidity()) {
      email.setAttribute('aria-invalid', 'true');
      email.setAttribute('aria-describedby', 'email-error');
      emailError.hidden = false;
      email.focus();
      return;
    }
    const sent = await startCheckout({
      amount: a,
      name: form.elements.name.value.trim(),
      email: email.value.trim(),
      anonymous: form.elements.anon.checked,
    });
    if (!sent) {
      done.hidden = false;
      done.querySelector('h3').focus?.();
    }
  });
  document.getElementById('pledge-reset').addEventListener('click', () => { done.hidden = true; btn.focus(); });
  refresh();
})();
