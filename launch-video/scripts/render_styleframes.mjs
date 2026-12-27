import {execFileSync} from 'node:child_process';
import {mkdirSync} from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const outDir = path.join(root, 'out', 'styleframes');
mkdirSync(outDir, {recursive: true});

const remotionCli = path.join(root, 'node_modules', '@remotion', 'cli', 'remotion-cli.js');

const frames = [
  {id: 'SF01-OpeningPoster', file: 'sf-01-opening-poster.png'},
  {id: 'SF02-StallCollage', file: 'sf-02-stall-collage.png'},
  {id: 'SF03-CarbonPause', file: 'sf-03-carbon-pause.png'},
  {id: 'SF04-OxideSlam', file: 'sf-04-oxide-slam.png'},
  {id: 'SF05-ModularStack3D', file: 'sf-05-modular-stack-3d.png'},
  {id: 'SF06-ProductZoomDemo', file: 'sf-06-product-zoom-demo.png'},
  {id: 'SF07-MeasuredNumerals', file: 'sf-07-measured-numerals.png'},
  {id: 'SF08-PagedKvFinale', file: 'sf-08-paged-kv-finale.png'},
];

for (const f of frames) {
  const outPath = path.join(outDir, f.file);
  console.log(`Rendering ${f.id} -> ${f.file}`);
  execFileSync(
    process.execPath,
    [remotionCli, 'still', 'src/index.ts', f.id, outPath, '--gl=angle'],
    {cwd: root, stdio: 'inherit'}
  );
}

console.log('All 8 FERRUM style frames rendered successfully.');
