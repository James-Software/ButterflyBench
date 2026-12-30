import { startInfo } from './info.js';
import { startPicker } from './picker.js';
import { startScene } from './scene.js';

const { place, field } = startScene();
const button = document.getElementById('move');
const status = document.getElementById('status');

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

document.querySelectorAll('.picker').forEach(startPicker);
document.querySelectorAll('.info').forEach(startInfo);
