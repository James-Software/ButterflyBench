// An info mark: its box opens on hover, keyboard focus and tap. The box is a popover, so the browser
// draws it above everything, and closes it on Escape or a press anywhere else.
const GAP = 10; // between the mark and its box
const MARGIN = 19; // between the box and the edge of the window
const DELAY = 100; // milliseconds of hovering before a box opens, so passing over a mark doesn't
const LINGER = 160; // milliseconds for the pointer to get from the mark to its box
const RECENT = 300; // milliseconds after a box closes in which the next one opens at once

let shown = null, last = null, closed = -Infinity; // the open box, the last one, and when that closed

export function startInfo(mark) {
  const box = document.getElementById(mark.getAttribute('popovertarget'));
  if (!box.showPopover) return;
  const table = mark.closest('.scroll');
  const isOpen = () => box.matches(':popover-open');
  let entering = 0, leaving = 0, touch = false, reading = false;

  function place() {
    const m = mark.getBoundingClientRect(), view = table.getBoundingClientRect(), middle = (m.left + m.right) / 2;
    if (middle < view.left || middle > view.right || m.bottom < 0 || m.top > innerHeight) return box.hidePopover(); // scrolled out of view
    const wide = document.documentElement.clientWidth, w = box.offsetWidth, h = box.offsetHeight;
    // Below the mark, else above it, else beside it. A window too small for all three lets the box cover the mark.
    const over = m.top - GAP - h, under = m.bottom + GAP, tall = innerHeight - MARGIN - h, right = m.right + GAP, left = m.left - GAP - w;
    const stacked = under <= tall || over >= MARGIN;
    const x = stacked || (right + w > wide - MARGIN && left < MARGIN) ? middle - w / 2 : right + w <= wide - MARGIN ? right : left;
    const y = under <= tall ? under : over >= MARGIN ? over : (m.top + m.bottom - h) / 2;
    const atX = Math.max(MARGIN, Math.min(x, wide - MARGIN - w)), atY = Math.max(MARGIN, Math.min(y, tall));
    box.style.left = `${atX}px`;
    box.style.top = `${atY}px`;
    box.style.transformOrigin = `${middle - atX}px ${(m.top + m.bottom) / 2 - atY}px`;
  }
  function open() {
    clearTimeout(entering);
    clearTimeout(leaving);
    if (!isOpen()) box.showPopover();
  }
  function close() {
    clearTimeout(entering);
    clearTimeout(leaving);
    if (isOpen()) box.hidePopover();
  }
  // Keys, and going from one box to the next, get no animation.
  const still = (b) => b.setAttribute('data-instant', '');
  const recent = () => shown || performance.now() - closed < RECENT;
  const keyed = (e) => { if (['Escape', 'Tab', 'Enter', ' '].includes(e.key)) still(box); };

  box.addEventListener('toggle', (e) => {
    const on = e.newState === 'open';
    mark.toggleAttribute('data-open', on);
    for (const [type, act] of [['scroll', place], ['resize', place], ['keydown', keyed]]) window[on ? 'addEventListener' : 'removeEventListener'](type, act, true);
    if (!on) return void (touch = false);
    place(); // also settles the styles, so an instant box can still leave with its animation
    box.removeAttribute('data-instant');
  });
  // Placed before the first frame it shows in.
  box.addEventListener('beforetoggle', (e) => {
    if (e.newState === 'open') {
      box.toggleAttribute('data-instant', mark.matches(':focus-visible') || (last !== box && !!recent()));
      if (shown) still(shown);
      shown = last = box;
      requestAnimationFrame(() => isOpen() && place());
    } else if (shown === box) {
      shown = null;
      closed = performance.now();
    }
  });

  for (const part of [mark, box]) {
    part.addEventListener('pointerenter', (e) => {
      if (e.pointerType !== 'mouse') return;
      clearTimeout(leaving);
      if (isOpen() || recent()) return open();
      clearTimeout(entering);
      entering = setTimeout(open, DELAY);
    });
    part.addEventListener('pointerleave', (e) => {
      // Browsers follow a tap with mouse events of their own, which shouldn't close what the tap opened.
      if (e.pointerType !== 'mouse' || touch) return;
      clearTimeout(entering);
      clearTimeout(leaving);
      leaving = setTimeout(() => { if (!mark.matches(':focus-visible')) close(); }, LINGER);
    });
  }
  mark.addEventListener('focus', () => { if (mark.matches(':focus-visible')) open(); });
  // A press inside the box takes focus from the mark, and shouldn't close what is being read.
  box.addEventListener('pointerdown', () => { reading = true; setTimeout(() => { reading = false; }, 500); });
  mark.addEventListener('blur', () => { if (!reading) close(); });
  mark.addEventListener('pointerdown', (e) => { touch = e.pointerType !== 'mouse'; });
  mark.addEventListener('click', (e) => {
    // The mark toggles its box by itself. For a mouse the box is already open, and stays open.
    if (e.detail === 0 || touch) return;
    e.preventDefault();
    open();
  });
}
