/**
 * Write one generation's data (species, moves, types, natures) from Pokemon Showdown to JSON for the Warp engine.
 * Facts only: which moves the engine can run is decided in warp_engine/tables.py. `handlers` names a move's code hooks.
 *
 *   node tools/parity/export_tables.js pokemon-showdown 4 > src/pokemon_codesign_env/warp_engine/data/gen4.json
 */
'use strict';
const path = require('path');
const { Dex } = require(path.join(path.resolve(process.argv[2] || 'pokemon-showdown'), 'dist/sim/dex'));
const gen = Number(process.argv[3] || 4);
const dex = Dex.mod(`gen${gen}`);

// Text, tier and later-generation fields that do not change how a move plays.
const IGNORED = new Set(['id', 'num', 'name', 'fullname', 'effectType', 'exists', 'gen', 'desc', 'shortDesc', 'isNonstandard', 'contestType', 'realMove',
	'zMove', 'maxMove', 'isZ', 'isMax', 'baseMoveType', 'hasSheerForceBoost', 'hasSheerForce', 'sourceEffect', 'nonGhostTarget', 'isViable', 'kingsrock']);

function handlers(object, prefix = '') {
	return Object.entries(object || {}).flatMap(([key, value]) => {
		if (typeof value === 'function' || (/^on[A-Z]/.test(key) && value !== undefined)) return [prefix + key]; // `onTryHit: false` is a hook too
		return ['self', 'condition', 'secondary'].includes(key) ? handlers(value, `${prefix}${key}.`) : [];
	});
}

const real = entry => entry.exists && entry.gen <= gen && !entry.isNonstandard;
const moves = {};
for (const move of dex.moves.all().filter(real)) {
	const facts = {};
	for (const [key, value] of Object.entries(move)) {
		if (IGNORED.has(key) || value === undefined || value === null || value === '' || typeof value === 'function') continue;
		if (value !== false || key === 'ignoreImmunity' && 'ignoreImmunity' in dex.data.Moves[move.id] || key === 'willCrit') facts[key] = value; // false is not the default here
	}
	moves[move.id] = { name: move.name, ...facts, handlers: handlers(move) };
}
const species = {};
for (const mon of dex.species.all().filter(real)) {
	species[mon.id] = { name: mon.name, types: mon.types, baseStats: mon.baseStats, gender: mon.gender, forme: mon.forme, ...(mon.maxHP && { maxHP: mon.maxHP }) };
}
const types = Object.fromEntries(dex.types.all().filter(real).map(type => [type.name, type.damageTaken]));
const natures = Object.fromEntries(dex.natures.all().map(nature => [nature.id, [nature.plus || null, nature.minus || null]]));
process.stdout.write(JSON.stringify({ gen, species, moves, types, natures }) + '\n');
