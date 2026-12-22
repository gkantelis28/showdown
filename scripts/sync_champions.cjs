// Export simulator metadata used by poke-env observations. Battle mechanics
// still run in Showdown; these tables prevent stale vanilla-gen9 features.
const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '..');
const server = path.resolve(process.argv[2] || path.join(root, 'vendor/pokemon-showdown'));
const format = process.argv[3] || 'gen9championsvgc2026regmd';
const reg = format.split('reg').pop();
// Each regulation extends the previous one's vocabulary.
const base = {mc: 'mb', md: 'mc'}[reg];
if (!base) throw new Error(`No base vocabulary for ${format}`);
const {Dex} = require(path.join(server, 'dist/sim/dex'));
const dex = Dex.forFormat(format);
if (!Dex.formats.get(format).exists) throw new Error(`Unknown format: ${format}`);
const dir = path.join(root, 'src/showdown_vgc_agent/data');
const vocab = JSON.parse(fs.readFileSync(path.join(dir, `reg_${base}_vocab.json`), 'utf8'));
vocab.format = format;
for (const [key, table] of [['items', dex.items], ['abilities', dex.abilities], ['moves', dex.moves]]) {
  // Append, never reorder established IDs.
  const additions = table.all().map(x => x.id).filter(x => !vocab[key].includes(x)).sort();
  vocab[key].push(...additions);
}
fs.writeFileSync(path.join(dir, `reg_${reg}_vocab.json`), JSON.stringify(vocab, null, 2) + '\n');
// poke-env consumes raw tables, not Dex Move objects: e.g. presence of
// isZ (even false) means a Z-move to its parser.
dex.includeData();
const moves = dex.data.Moves;
const pokedex = Object.fromEntries(dex.species.all().map(m => [m.id,
  {...dex.data.Pokedex[m.id], baseSpecies: m.baseSpecies || m.id}]));
const commit = require('child_process').execFileSync('git', ['-C', server, 'rev-parse', 'HEAD'], {encoding:'utf8'}).trim();
fs.writeFileSync(path.join(dir, `champions_dex_${reg}.json`), JSON.stringify(
  {format, showdown_commit:commit, moves, pokedex,
   mega_stones: Object.fromEntries(dex.items.all().filter(i => i.megaStone).map(i => [i.id, i.megaStone]))},
  (key, value) => typeof value === 'function' ? value.name || key : value) + '\n');
console.log(`Exported Champions metadata at ${commit}`);
