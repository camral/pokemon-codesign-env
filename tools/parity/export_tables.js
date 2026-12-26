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

/** The event callbacks an effect has. An `on...` key that is set to undefined switches an inherited callback off.
 * From Gen 5 an ability or item with `onStart` and no switch-in callback starts at a switch-in, in the order its `onSwitchIn...` keys give. */
function hooks(effect) {
	const keys = Object.keys(effect).filter(key => /^on[A-Z]/.test(key) && !/(Order|Priority)$/.test(key) && effect[key] !== undefined && !(key === 'onEat' && !effect[key]));
	const starts = gen > 4 && ['Ability', 'Item'].includes(effect.effectType) && keys.includes('onStart');
	if (starts && !keys.includes('onSwitchIn') && !keys.includes('onAnySwitchIn')) keys.push('onSwitchIn');
	return Object.fromEntries(keys.map(key => [key, ['Order', 'Priority', 'SubOrder'].map(part => effect[key + part] || 0)]));
}

/** Where an effect stands at the end of a turn: [order, priority, subOrder,
                                                  whether it does something]. A condition that only counts down has an order without a callback. */
function residual(effect) {
	for (const event of ['onSideResidual', 'onResidual', 'onFieldResidual']) {
		if (effect[event] || effect[event + 'Order']) return [effect[event + 'Order'] || 0, effect[event + 'Priority'] || 0, effect[event + 'SubOrder']
                                                        || 0, effect[event] ? 1 : 0];
	}
	return [0, 0, 0, 0];
}

// Move lists that Showdown keeps inside a callback: read them from its source
const listed = callback => new Set([...String(callback).matchAll(/"([a-z0-9]+)"/g)].map(match => match[1]));
const flinches = listed(dex.items.get('kingsrock').onModifyMove), unmirrored = listed(dex.moves.get('mirrormove').onHit);
const generator = require(path.join(path.resolve(process.argv[2] || 'pokemon-showdown'), 'dist/sim/teams')).Teams.getGenerator(`gen${gen}randombattle`);
/** The formes that the generator's `getForme` draws from, or the only one: answer its draws one after another */
function drawnFormes(mon) {
	const names = [];
	let count = 0;
	for (let k = 0; k < Math.max(count, 1); k++) {
		generator.sample = items => { count = items.length; return items[k]; };
		names.push(dex.toID(generator.getForme(mon)));
	}
	delete generator.sample;
	return { formes: names, drawn: count > 0 };
}
// Random battles use a few entries that the games never released: Floette-Eternal, its Light of Ruin and the Gen 7 Magearna-Original
const played = new Set(Object.entries(generator.randomSets).flatMap(([id, { sets }]) =>
	[id, ...drawnFormes(dex.species.get(id)).formes, ...sets.flatMap(set => set.movepool)]));
const real = entry => entry.exists && entry.gen <= gen && (!entry.isNonstandard || gen > 4 && played.has(entry.id) ||
	entry.isNonstandard === 'Unobtainable' && entry.flags?.metronome); // Metronome still calls the moves nobody learns any more
// The design space also offers what a generation's own games left out, as Custom Game accepts it: Abra in Gen 9, for one
const offered = entry => real(entry) || gen > 4 && entry.exists && entry.gen <= gen && !['CAP', 'Custom', 'Future'].includes(entry.isNonstandard) &&
	!(entry.isZ && gen !== 7) && !(entry.isMax && gen !== 8);
const moves = {};
for (const move of dex.moves.all().filter(entry => offered(entry) && !entry.placeholderFor)) { // typed Hidden Powers share the real one's id
	const facts = {};
	for (const [key, value] of Object.entries(move)) {
		if (IGNORED.has(key) || value === undefined || value === null || value === '' || typeof value === 'function') continue;
		if (value !== false || key === 'ignoreImmunity' && 'ignoreImmunity' in dex.data.Moves[move.id]
      || key === 'willCrit') facts[key] = value; // false is not the default here
	}
	const lists = { ...(gen < 5 && flinches.has(move.id) && { kingsrock: 1 }), ...(gen < 5 && unmirrored.has(move.id) && { nomirror: 1 }) };
	const flags = { ...move.flags, ...lists };
	if (!real(move)) delete flags.metronome; // it does not call these
	if (gen === 7) Object.assign(facts, move.isZ && { isZ: true }, move.zMove && { zMove: move.zMove });
	if (gen === 8) Object.assign(facts, move.isMax && { isMax: true }, move.maxMove && { maxMove: move.maxMove });
	moves[move.id] = { num: move.num, name: move.name, ...facts, flags, handlers: handlers(move), hooks: hooks(move) };
}
const species = {};
const every = dex.species.all().filter(offered);
for (const mon of [...every, ...every.flatMap(entry => (entry.cosmeticFormes || []).map(name => dex.species.get(name)).filter(offered))]) {
	species[mon.id] = { name: mon.name, num: mon.num, types: mon.types, baseStats: mon.baseStats, gender: mon.gender, forme: mon.forme,
                    baseSpecies: mon.baseSpecies,
		weight: mon.weighthg, ...(mon.nfe && { nfe: 1 }), ...(mon.tags.includes('Paradox') && { paradox: 1 }), abilities: Object.values(mon.abilities).map(name => dex.abilities.get(name).id).filter(Boolean), ...(mon.maxHP && { maxHP: mon.maxHP }),
		...(gen === 8 && mon.cannotDynamax && { cannotDynamax: 1 }), ...(gen === 8 && mon.canGigantamax && { gMax: dex.toID(mon.canGigantamax) }) };
}
/** The data of the random team generator. What its MoveCounter counts for each move is asked of the generator itself. */
function randomTeams() {
	const teams = generator, mons = {}, used = {};
	for (const [id, { sets }] of Object.entries(teams.randomSets)) {
		const mon = dex.species.get(id), items = mon.requiredItems || [];
		if (items.length > 1 || mon.requiredMove || mon.battleOnly) throw new Error(`The random team generator is not ready for ${id}`);
		mons[id] = { level: teams.getLevel(mon), item: items.length ? dex.items.get(items[0]).id : '', cosmetic: (mon.cosmeticFormes || []).map(name => dex.toID(name)),
			sets: sets.map(set => ({ ...set, abilities: (set.abilities || []).map(name => dex.toID(name)) })) };
		for (const move of sets.flatMap(set => set.movepool)) used[move] = true;
	}
	for (const id of Object.keys(used)) {
		const move = dex.moves.get(id), counter = teams.queryMoves(new Set([id]), dex.species.get('ditto'), '', []);
		const counts = Object.fromEntries(['skilllink', 'recoil', 'setup', 'hazards', 'recovery'].map(key => [key, counter.get(key)]));
		used[id] = { type: move.type, category: move.category, power: !!(move.basePower || move.basePowerCallback), priority: move.priority,
			damaging: !!(move.damage || move.damageCallback), counts };
	}
	return { mons, moves: used, noStab: teams.noStab, priorityPokemon: teams.priorityPokemon, statusMoves: teams.cachedStatusMoves,
		hiddenIvs: Object.fromEntries(dex.types.all().map(type => [type.name, type.HPivs || {}])) };
}
/** The same for Gen 1, whose generator has lists of moves instead of roles */
function firstRandomTeams() {
	const teams = generator, mons = {}, played = new Set(), lists = ['moves', 'essentialMoves', 'exclusiveMoves', 'comboMoves'];
	for (const name of Object.keys(teams.getPokemonPool('Normal', [], false, Object.keys(teams.randomData))[0])) {
		const mon = dex.species.get(name), data = teams.randomData[mon.id];
		mons[mon.id] = { level: teams.getLevel(mon), ...Object.fromEntries(lists.map(list => [list, data[list] || []])) };
		for (const move of lists.flatMap(list => data[list] || [])) played.add(move);
	}
	const usesAttack = move => move.category === 'Physical' && !move.damageCallback && !move.damage;
	return { mons, physical: [...played].filter(id => usesAttack(dex.moves.get(id))) };
}
/** The same for Gens 5 to 9 */
function modernRandomTeams() {
	const teams = generator, mons = {}, moves = {};
	const moveId = name => (name.startsWith('hiddenpower') ? name : dex.moves.get(name).id); // typed Hidden Powers keep their own names
	const itemId = name => dex.items.get(name).id;
	const facts = move => ({ type: move.type, category: move.category, power: !!(move.basePower || move.basePowerCallback), priority: move.priority,
		damaging: !!(move.damage || move.damageCallback) });
	for (const [id, { sets }] of Object.entries(teams.randomSets)) {
		const mon = dex.species.get(id);
		const mega = mon.battleOnly && !mon.requiredAbility; // the generator chooses moves for the ability that a Mega Evolution has
		mons[id] = { level: teams.getLevel(mon), items: (mon.requiredItems || []).map(itemId), move: mon.requiredMove ? moveId(mon.requiredMove) : '',
			...drawnFormes(mon), nfe: !!mon.nfe, mega: !!mon.isMega, gigantamax: mon.name.endsWith('-Gmax'),
			sets: sets.map(set => ({ role: set.role, movepool: set.movepool.map(moveId), abilities: set.abilities.map(name => dex.toID(name)),
				traits: (gen >= 6 && gen <= 8 && mega ? Object.values(mon.abilities) : set.abilities).map(name => dex.toID(name)),
				types: set.teraTypes || set.preferredTypes || [] })) };
		for (const move of mons[id].sets.flatMap(set => set.movepool)) moves[move] = true;
	}
	const keys = ['technician', 'skilllink', 'recoil', 'ironfist', 'sheerforce', 'physicalsetup', 'speedsetup', 'setup', 'hazards', 'recovery'];
	for (const id of Object.keys(moves)) {
		const counter = teams.queryMoves(new Set([id]), dex.species.get('ditto'), '', []), called = [...counter.basePowerMoves][0];
		moves[id] = { ...facts(dex.moves.get(id)), counts: Object.fromEntries(keys.map(key => [key, counter.get(key)])),
			...(called && called.id !== dex.moves.get(id).id && { called: facts(called) }) }; // Nature Power counts as the move that it calls
	}
	const [formes, start] = teams.getPokemonPool('', [], false, Object.keys(teams.randomSets));
	const { ZeroAttackHPIVs } = require(path.join(path.resolve(process.argv[2] || 'pokemon-showdown'), 'dist/data/random-battles/gen7/teams'));
	const capital = Object.fromEntries(dex.types.names().map(name => [dex.toID(name), name]));
	return { mons, moves, noStab: teams.noStab, priorityPokemon: teams.priorityPokemon, statusMoves: teams.cachedStatusMoves.filter(id => moves[id]),
		formes, start, monotypes: dex.types.names().filter(name => name !== 'Stellar').length,
		hiddenIvs: Object.fromEntries(dex.types.all().map(type => [type.name, type.HPivs || {}])),
		zeroAttackIvs: Object.fromEntries(Object.entries(ZeroAttackHPIVs).map(([type, ivs]) => [capital[type], ivs])),
		crystals: gen === 7 ? dex.items.all().filter(item => real(item) && item.zMove).map(item => item.id) : [],
		typeCrystals: gen === 7 ? Object.fromEntries(dex.types.names().map(name => [name, name === 'Normal' ? 'normaliumz'
			: itemId(dex.species.get(`Arceus-${name}`).requiredItems[1])])) : {} };
}
const abilities = {}, theirs = new Set(['noability', ...Object.values(species).flatMap(mon => mon.abilities)]); // with a later one that a species has
for (const ability of dex.abilities.all().filter(entry => offered(entry) || theirs.has(entry.id))) {
	abilities[ability.id] = { name: ability.name, flags: ability.flags, suppressWeather: !!ability.suppressWeather, residual: residual(ability),
                          hooks: hooks(ability) };
}
const items = {};
// Random Leagues play by the rules of Gen 9: older trainers keep a Mega Stone and Z-Crystals
const kept = new Set(gen === 9 ? ['gardevoirite', 'flyiniumz', 'ghostiumz', 'rockiumz', 'steeliumz', 'wateriumz'] : []);
for (const item of dex.items.all().filter(entry => real(entry) || kept.has(entry.id))) {
	items[item.id] = { name: item.name, isBerry: item.isBerry, isChoice: !!item.isChoice, ignoreKlutz: !!item.ignoreKlutz, plate: item.onPlate || '',
                   naturalGift: item.naturalGift,
		fling: item.fling && { ...item.fling, effect: item.fling.effect ? String(item.fling.effect)
                        : undefined }, ...(item.boosts && { boosts: item.boosts }), ...(item.megaStone && { megaStone: Object.entries(item.megaStone).map(names => names.map(dex.toID)) }), ...(item.zMove && { zMove: dex.toID(item.zMove === true ? '' : item.zMove), zMoveFrom: dex.toID(item.zMoveFrom),
			zMoveType: item.zMoveType || '', users: (item.itemUser || []).map(dex.toID) }), residual: residual(item), hooks: hooks(item) };
}
/** The number of the species that an item cannot be taken from, -1 if nobody loses it */
const keeper = item => (item.onTakeItem === false ? -1 : gen > 4 ? Number((String(item.onTakeItem || '').match(/num === (\d+)/) || [])[1] || 0) : 0);
/** The number of the species that does not lose an item, whoever takes it: that of a Mega Stone, for one. -1: all Paradox Pokemon */
function owner(item) {
	const named = item.megaStone ? Object.keys(item.megaStone)[0] : (String(item.onTakeItem || '').match(/baseSpecies === "(\w+)"/) || [])[1];
	return named ? dex.species.get(named).num : -Number(String(item.onTakeItem || '').includes('Paradox'));
}
for (const id of Object.keys(items)) Object.assign(items[id], { keeper: keeper(dex.items.get(id)), owner: owner(dex.items.get(id)) });
const conditions = {};
const named = [...Object.keys(dex.data.Conditions), ...['Moves', 'Items', 'Abilities'].flatMap(kind =>
	// A removed move's condition can still come from another move: Psychic Noise blocks healing
	Object.keys(dex.data[kind]).filter(id => dex.data[kind][id].condition && (real(dex[kind.toLowerCase()].get(id)) || kind === 'Moves' && dex.moves.get(id).gen <= gen)))];
for (const id of named) {
	const condition = dex.conditions.getByID(id);
	conditions[id] = { type: condition.effectType, duration: condition.duration || 0, noCopy: !!condition.noCopy, residual: residual(condition),
                   hooks: hooks(condition) };
}
const types = Object.fromEntries(dex.types.all().filter(real).map(type => [type.name, type.damageTaken]));
const natures = Object.fromEntries(dex.natures.all().map(nature => [nature.id, [nature.plus || null, nature.minus || null]]));
process.stdout.write(JSON.stringify({ gen, species, moves, abilities, items, conditions, types, natures, random: gen === 1 ? firstRandomTeams() : gen < 5 ? randomTeams() : modernRandomTeams() }) + '\n');
