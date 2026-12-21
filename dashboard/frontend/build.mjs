import {build} from 'esbuild';
import {copyFileSync} from 'node:fs';

await build({
  entryPoints: ['app.jsx'], bundle: true, minify: true, external: ['/*.woff2'],
  outfile: 'public/app.js', target: 'es2020', legalComments: 'external',
  define: {'process.env.NODE_ENV':'"production"'}
});
const font='node_modules/@fontsource-variable/inter/';
for (const set of ['latin','cyrillic']) {
  copyFileSync(font+'files/inter-'+set+'-wght-normal.woff2','public/'+set+'.woff2');
}
copyFileSync(font+'LICENSE','public/inter-license.txt');
for (const pkg of ['lucide-react','react','react-dom']) {
  copyFileSync('node_modules/'+pkg+'/LICENSE','public/'+pkg+'-license.txt');
}
