import { createField } from './field.js';

const place = document.querySelector('.place');
const button = document.getElementById('move');
const status = document.getElementById('status');
const canvas = document.getElementById('field');
const field = createField(canvas);

let moved = false;
button.addEventListener('click', () => {
  moved = !moved;
  place.classList.toggle('moved', moved);
  for (const el of place.querySelectorAll('.was, .say')) el.toggleAttribute('aria-hidden', moved);
  for (const el of place.querySelectorAll('.now, .undo')) el.toggleAttribute('aria-hidden', !moved);
  for (const el of place.querySelectorAll('[aria-hidden=""]')) el.setAttribute('aria-hidden', 'true');
  status.textContent = moved
    ? 'City is now Seattle. Time zone is now Pacific. Commute is now unknown. Sister is still Maya.'
    : 'Back to Boston, Eastern, 25 minutes. Sister is still Maya.';
  field?.turn(moved);
});

// Touching the field sends a ripple through it without changing any facts.
place.addEventListener('pointerdown', (e) => {
  if (!e.target.closest('button')) field?.touch(e.clientX, e.clientY);
});

// The results picker: links down to each table until here, tabs that swap them after.
const picker = document.querySelector('.picker');
const panels = document.querySelector('.panels');
const tabs = [...picker.children];
const panelOf = new Map(tabs.map((tab) => [tab, document.getElementById(tab.hash.slice(1))]));

function show(tab) {
  // A shorter table can't pull the page up from under the pointer.
  const below = document.documentElement.getBoundingClientRect().bottom - panels.getBoundingClientRect().bottom;
  const needed = innerHeight - panels.getBoundingClientRect().top - below;
  for (const t of tabs) {
    const on = t === tab;
    t.setAttribute('aria-selected', on);
    t.tabIndex = on ? 0 : -1;
    panelOf.get(t).hidden = !on;
  }
  panels.style.minHeight = `${Math.max(0, needed)}px`;
}

function pick(tab) {
  show(tab);
  tab.focus({ preventScroll: true });
  history.replaceState(null, '', tab.hash);
}

// A link to one table, such as /#retrieval-long, opens on it.
function follow() {
  const tab = tabs.find((t) => t.hash === location.hash);
  if (!tab) return;
  show(tab);
  document.getElementById('results').scrollIntoView();
}

picker.setAttribute('role', 'tablist');
for (const [tab, panel] of panelOf) {
  // Renamed so the browser doesn't scroll a link past the picker to the panel.
  panel.id = `panel-${panel.id}`;
  panel.setAttribute('role', 'tabpanel');
  tab.setAttribute('role', 'tab');
  tab.setAttribute('aria-controls', panel.id);
}
show(tabs[0]);
follow();
addEventListener('hashchange', follow);

picker.addEventListener('click', (e) => {
  const tab = e.target.closest('a');
  if (!tab || e.metaKey || e.ctrlKey || e.shiftKey) return;
  e.preventDefault();
  pick(tab);
});
picker.addEventListener('keydown', (e) => {
  const i = tabs.indexOf(e.target);
  const to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1, ' ': i }[e.key];
  if (to === undefined || i < 0) return;
  e.preventDefault();
  pick(tabs.at(to % tabs.length));
});
