import { createField } from './field.js';

// The valley at the top of a page. Touching it sends a gust through it. On a page without the button
// the change has already happened.
export function startScene() {
  const place = document.querySelector('.place');
  const field = createField(document.getElementById('field'), { changed: !document.getElementById('move') });
  place.addEventListener('pointerdown', (e) => {
    if (!e.target.closest('a, button')) field?.touch(e.clientX, e.clientY);
  });
  return { place, field };
}
