import { startPicker } from './picker.js';
import { startScene } from './scene.js';

startScene();
document.querySelectorAll('.picker').forEach(startPicker);
