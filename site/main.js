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
