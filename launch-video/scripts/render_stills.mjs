import {execFileSync} from 'node:child_process';
import {mkdirSync} from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const stillsDir = path.join(root, 'out', 'stills');
mkdirSync(stillsDir, {recursive: true});

const remotionCli = path.join(root, 'node_modules', '@remotion', 'cli', 'remotion-cli.js');

const targets = [
  {comp: 'Scene01-Opening', frame: 185, file: 'anim-01-opening.png'},
  {comp: 'Scene02-Collage', frame: 185, file: 'anim-02-collage.png'},
  {comp: 'Scene03-Pause', frame: 95, file: 'anim-03-pause.png'},
  {comp: 'Scene03-Pause', frame: 164, file: 'anim-03-iris-burst.png'},
  {comp: 'Scene04-OxideSlam', frame: 150, file: 'anim-04-oxide-slam.png'},
  {comp: 'Scene05-Stack3D', frame: 230, file: 'anim-05-stack-3d.png'},
  {comp: 'Scene06-ProductZoom', frame: 265, file: 'anim-06-toggle-on.png'},
  {comp: 'Scene07-Numerals', frame: 265, file: 'anim-07-numerals.png'},
  {comp: 'Scene08-Finale', frame: 220, file: 'anim-08-finale.png'},
  {comp: 'FerrumVerticalCut', frame: 980, file: 'anim-vertical-toggle.png'},
  {comp: 'FerrumVerticalCut', frame: 1460, file: 'anim-vertical-finale.png'},
];

for (const t of targets) {
  const outPath = path.join(stillsDir, t.file);
  console.log(`Rendering ${t.comp} @ frame ${t.frame} -> ${t.file}`);
  execFileSync(
    process.execPath,
    [remotionCli, 'still', 'src/index.ts', t.comp, outPath, `--frame=${t.frame}`, '--gl=angle'],
    {cwd: root, stdio: 'inherit'}
  );
}
console.log('All animated QA keyframes rendered successfully.');
