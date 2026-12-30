// An info mark: its box opens on hover, keyboard focus and tap. The box is a popover, so the browser
// draws it above everything, and closes it on Escape or a press anywhere else.
const GAP = 10;    // between the mark and its box
const MARGIN = 19; // between the box and the edge of the window
const LINGER = 160; // milliseconds for the pointer to get from the mark to its box

export function startInfo(mark) {
  const box = document.getElementById(mark.getAttribute('popovertarget'));
  if (!box.showPopover) return;
  const table = mark.closest('.scroll');
  const isOpen = () => box.matches(':popover-open');
  let leaving = 0, touch = false, reading = false;

  function place() {
    const m = mark.getBoundingClientRect(), view = table.getBoundingClientRect(), middle = (m.left + m.right) / 2;
    if (middle < view.left || middle > view.right || m.bottom < 0 || m.top > innerHeight) return box.hidePopover(); // scrolled out of view
    const wide = document.documentElement.clientWidth, w = box.offsetWidth, h = box.offsetHeight;
    // Below the mark, else above it, else beside it. A window too small for all three lets the box cover the mark.
    const over = m.top - GAP - h, under = m.bottom + GAP, tall = innerHeight - MARGIN - h, right = m.right + GAP, left = m.left - GAP - w;
    const stacked = under <= tall || over >= MARGIN;
    const x = stacked || (right + w > wide - MARGIN && left < MARGIN) ? middle - w / 2 : right + w <= wide - MARGIN ? right : left;
    const y = under <= tall ? under : over >= MARGIN ? over : (m.top + m.bottom - h) / 2;
    box.style.left = `${Math.max(MARGIN, Math.min(x, wide - MARGIN - w))}px`;
    box.style.top = `${Math.max(MARGIN, Math.min(y, tall))}px`;
  }
  function open() {
    clearTimeout(leaving);
    if (!isOpen()) box.showPopover();
  }
  function close() {
    clearTimeout(leaving);
    if (isOpen()) box.hidePopover();
  }

  box.addEventListener('toggle', (e) => {
    const on = e.newState === 'open';
    mark.toggleAttribute('data-open', on);
    for (const [target, type] of [[window, 'scroll'], [window, 'resize']]) target[on ? 'addEventListener' : 'removeEventListener'](type, place, true);
    if (on) place();
    else touch = false;
  });
  // Placed before the first frame it shows in.
  box.addEventListener('beforetoggle', (e) => { if (e.newState === 'open') requestAnimationFrame(() => isOpen() && place()); });

  for (const part of [mark, box]) {
    part.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') open(); });
    part.addEventListener('pointerleave', (e) => {
      // Browsers follow a tap with mouse events of their own, which shouldn't close what the tap opened.
      if (e.pointerType !== 'mouse' || touch) return;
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
