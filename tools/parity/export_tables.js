/**
 * Write one generation's data (species, moves, abilities, items, conditions, types, natures) from Pokemon Showdown to JSON for the Warp engine.
 * Facts only: which moves the engine can run is decided in warp_engine/tables.py. `handlers` names a move's code hooks.
 * `hooks` of abilities, items, conditions and moves map each event callback to its [order, priority, subOrder], as `resolvePriority` reads them.
 *
 *   node tools/parity/export_tables.js pokemon-showdown 4 > src/pokemon_codesign_env/warp_engine/data/gen4.json
 */
'use strict';
const path = require('path');
const { Dex } = require(path.join(path.resolve(process.argv[2] || 'pokemon-showdown'), 'dist/sim/dex'));
const gen = Number(process.argv[3] || 4);
const dex = Dex.mod(`gen${gen}`);

// Text, tier and later-generation fields that do not change how a move plays.
const IGNORED = new Set(['id', 'num', 'name', 'fullname', 'effectType', 'exists', 'gen', 'desc', 'shortDesc', 'isNonstandard', 'contestType',
                         'realMove',
	'zMove', 'maxMove', 'isZ', 'isMax', 'baseMoveType', 'hasSheerForceBoost', 'hasSheerForce', 'sourceEffect', 'nonGhostTarget', 'isViable',
 'kingsrock']);

function handlers(object, prefix = '') {
	return Object.entries(object || {}).flatMap(([key, value]) => {
		if (typeof value === 'function' || (/^on[A-Z]/.test(key) && value !== undefined)) return [prefix + key]; // `onTryHit: false` is a hook too
		return ['self', 'condition', 'secondary'].includes(key) ? handlers(value, `${prefix}${key}.`) : [];
	});
}

/** The event callbacks an effect has. An `on...` key that is set to undefined switches an inherited callback off. */
function hooks(effect) {
	return Object.fromEntries(Object.keys(effect).filter(key => /^on[A-Z]/.test(key) && !/(Order|Priority)$/.test(key) && effect[key] !== undefined)
		.map(key => [key, ['Order', 'Priority', 'SubOrder'].map(part => effect[key + part] || 0)]));
}

/** Where an effect stands at the end of a turn: [order, priority, subOrder,
                                                  whether it does something]. A condition that only counts down has an order without a callback. */
function residual(effect) {
	for (const event of ['onResidual', 'onSideResidual', 'onFieldResidual']) {
		if (effect[event] || effect[event + 'Order']) return [effect[event + 'Order'] || 0, effect[event + 'Priority'] || 0, effect[event + 'SubOrder']
                                                        || 0, effect[event] ? 1 : 0];
	}
	return [0, 0, 0, 0];
}

// Move lists that Showdown keeps inside a callback: read them from its source
const listed = callback => new Set([...String(callback).matchAll(/"([a-z0-9]+)"/g)].map(match => match[1]));
const flinches = listed(dex.items.get('kingsrock').onModifyMove), unmirrored = listed(dex.moves.get('mirrormove').onHit);
const real = entry => entry.exists && entry.gen <= gen && !entry.isNonstandard;
const moves = {};
for (const move of dex.moves.all().filter(entry => real(entry) && !entry.placeholderFor)) { // typed Hidden Powers share the real one's id
	const facts = {};
	for (const [key, value] of Object.entries(move)) {
		if (IGNORED.has(key) || value === undefined || value === null || value === '' || typeof value === 'function') continue;
		if (value !== false || key === 'ignoreImmunity' && 'ignoreImmunity' in dex.data.Moves[move.id]
      || key === 'willCrit') facts[key] = value; // false is not the default here
	}
	const lists = { ...(gen === 4 && flinches.has(move.id) && { kingsrock: 1 }), ...(gen === 4 && unmirrored.has(move.id) && { nomirror: 1 }) };
	moves[move.id] = { num: move.num, name: move.name, ...facts, flags: { ...move.flags, ...lists }, handlers: handlers(move), hooks: hooks(move) };
}
const species = {};
for (const mon of dex.species.all().filter(real)) {
	species[mon.id] = { name: mon.name, num: mon.num, types: mon.types, baseStats: mon.baseStats, gender: mon.gender, forme: mon.forme,
                    baseSpecies: mon.baseSpecies,
		weight: mon.weighthg, abilities: Object.values(mon.abilities).map(name => dex.abilities.get(name).id), ...(mon.maxHP && { maxHP: mon.maxHP }) };
}
const abilities = {};
for (const ability of dex.abilities.all().filter(entry => real(entry) || entry.id === 'noability')) {
	abilities[ability.id] = { name: ability.name, flags: ability.flags, suppressWeather: !!ability.suppressWeather, residual: residual(ability),
                          hooks: hooks(ability) };
}
const items = {};
for (const item of dex.items.all().filter(real)) {
	items[item.id] = { name: item.name, isBerry: item.isBerry, isChoice: !!item.isChoice, ignoreKlutz: !!item.ignoreKlutz, plate: item.onPlate || '',
                   naturalGift: item.naturalGift,
		fling: item.fling && { ...item.fling, effect: item.fling.effect ? String(item.fling.effect)
                        : undefined }, residual: residual(item), hooks: hooks(item) };
}
const conditions = {};
const named = [...Object.keys(dex.data.Conditions), ...['Moves', 'Items', 'Abilities'].flatMap(kind =>
	Object.keys(dex.data[kind]).filter(id => dex.data[kind][id].condition && real(dex[kind.toLowerCase()].get(id))))];
for (const id of named) {
	const condition = dex.conditions.getByID(id);
	conditions[id] = { type: condition.effectType, duration: condition.duration || 0, noCopy: !!condition.noCopy, residual: residual(condition),
                   hooks: hooks(condition) };
}
const types = Object.fromEntries(dex.types.all().filter(real).map(type => [type.name, type.damageTaken]));
const natures = Object.fromEntries(dex.natures.all().map(nature => [nature.id, [nature.plus || null, nature.minus || null]]));
process.stdout.write(JSON.stringify({ gen, species, moves, abilities, items, conditions, types, natures }) + '\n');
