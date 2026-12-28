import { createField } from './field.js';

// The flower field at the top of a page. Touching it sends a ripple through it.
export function startScene() {
  const place = document.querySelector('.place');
  const field = createField(document.getElementById('field'));
  place.addEventListener('pointerdown', (e) => {
    if (!e.target.closest('a, button')) field?.touch(e.clientX, e.clientY);
  });
  return { place, field };
}
