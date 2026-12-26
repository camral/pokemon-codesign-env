import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from poke_env.battle import Pokemon

from pokemon_codesign_env import bundled


def _asks_showdown(format_id: str, showdown_path: Path | str) -> bool:
    """Whether to ask Showdown about a format: always if it is built, else the bundled answers serve the formats that have some."""
    if shutil.which("node") is not None and (Path(showdown_path) / "dist" / "sim" / "dex.js").is_file():
        return True
    if format_id not in bundled.FORMATS:
        raise RuntimeError(f"{format_id!r} needs Node.js and a built Pokemon Showdown at {showdown_path} (see pokemon-codesign-install-showdown); "
                           "only the Custom Game and League formats do without")
    return False


def get_format_rules(format_id: str, showdown_path: Path) -> dict[str, object]:
    """Return the resolved rules for a Pokemon Showdown format."""
    if not _asks_showdown(format_id, showdown_path):
        return bundled.format_rules(format_id)
    script = """
        const { Dex } = require('./dist/sim/dex');
        const { TeamValidator } = require('./dist/sim/team-validator');

        const formatId = process.argv[1];
        const format = Dex.formats.get(formatId);
        if (!format.exists) {
            throw new Error(`Unknown Pokemon Showdown format: ${formatId}`);
        }

        const dex = Dex.forFormat(format);
        const ruleTable = TeamValidator.get(format.id).ruleTable;
        const usesAwakeningValues = dex.currentMod === 'gen7letsgo';
        const usesStatPoints = dex.currentMod.startsWith('champions');

        console.log(JSON.stringify({
            format_id: format.id,
            format_name: format.name,
            generation: dex.gen,
            min_team_size: ruleTable.minTeamSize,
            max_team_size: ruleTable.maxTeamSize,
            picked_team_size: ruleTable.pickedTeamSize,
            // Custom Game allows 24 moves; a Pokemon never has more than 4 here, as in the games.
            max_move_count: Math.min(4, ruleTable.maxMoveCount),
            min_level: ruleTable.minLevel,
            max_level: ruleTable.maxLevel,
            default_level: ruleTable.defaultLevel,
            adjust_level: ruleTable.adjustLevel,
            adjust_level_down: ruleTable.adjustLevelDown,
            ev_limit: ruleTable.evLimit,
            ev_per_stat_cap: usesAwakeningValues ? 200 : usesStatPoints ? 32 : 255,
            iv_max: dex.gen <= 2 ? 30 : 31,
            supports_tera_type: (
                dex.gen === 9 && !dex.currentMod.startsWith('champions') &&
                !ruleTable.has('terastalclause')
            ) || ruleTable.has('bonustypemod'),
        }));
    """

    result = subprocess.run(["node", "-e", script, format_id], cwd=showdown_path, capture_output=True, check=False, text=True)
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Could not resolve Pokemon Showdown format {format_id!r}: {message}")

    return json.loads(result.stdout)


_CATALOG_CACHE: dict[tuple[str, str, tuple[int, ...], tuple[str, ...]], dict] = {}


def seed_parameter_catalogs(catalogs: dict[tuple[str, str, tuple[int, ...], tuple[str, ...]], dict]) -> None:
    """Populate the per-process parameter catalog cache with pre-resolved entries."""
    _CATALOG_CACHE.update(catalogs)


def get_parameter_catalog(
    format_id: str,
    showdown_path: Path,
    generations_allowed: tuple[int, ...] | None = None,
    types_allowed: tuple[str, ...] | None = None,
) -> tuple[tuple[str, str, tuple[int, ...], tuple[str, ...]], dict]:
    """Return ``(cache_key, catalog)`` for a format and filter pair, resolving once per process."""
    resolved = str(Path(showdown_path).resolve())
    gens = tuple(sorted(set(generations_allowed or ())))
    types = tuple(sorted({pokemon_type.lower() for pokemon_type in types_allowed or ()}))
    key = (format_id, resolved, gens, types)
    return key, _get_parameter_catalog(*key)


def _get_parameter_catalog(
    format_id: str, showdown_path: str, generations_allowed: tuple[int, ...], types_allowed: tuple[str, ...]
) -> dict:
    """Load every configurable value for a format in one Showdown process."""
    key = (format_id, showdown_path, generations_allowed, types_allowed)
    cached = _CATALOG_CACHE.get(key)
    if cached is not None:
        return cached
    if not _asks_showdown(format_id, showdown_path):
        return _CATALOG_CACHE.setdefault(key, bundled.parameter_catalog(format_id, generations_allowed, types_allowed))
    script = """
        const { Dex } = require('./dist/sim/dex');
        const { TeamValidator } = require('./dist/sim/team-validator');

        const formatId = process.argv[1];
        const filters = JSON.parse(process.argv[2]);
        const format = Dex.formats.get(formatId);
        if (!format.exists) {
            throw new Error(`Unknown Pokemon Showdown format: ${formatId}`);
        }

        const dex = Dex.forFormat(format);
        const validator = TeamValidator.get(format.id);
        const generations = filters.generations;
        const types = filters.types.map(type => type.toLowerCase());
        // Tiered formats already ban future Pokemon through their rules, but a Custom Game strips
        // those rules, so [Gen 4] Custom Game would otherwise offer Alcremie. Every format is
        // restricted to the Pokemon of its own generation, which is also what poke-env assumes
        // when it looks a species up in the battle generation's pokedex.
        // A forme that only appears mid-battle, such as Swampert-Mega or Castform-Sunny, cannot be
        // put in a team: Showdown answers "Swampert-Mega transforms in-battle with Swampert". One
        // that requires a specific item or move, such as Arceus-Fire or Genesect-Shock, is only
        // legal while holding it, which a team search choosing species and items independently
        // cannot guarantee. Both are excluded so every offered species is directly usable.
        // isNonstandard covers several unrelated things, so only some of its values disqualify a
        // species. CAP entries are fan-made and Custom ones are glitches such as MissingNo., and
        // neither is a Pokemon this benchmark should design with. Future ones belong to a later
        // game than this dex even though their generation number matches, such as the Hisui formes
        // in Generation 8, so excluding them is the same restriction species.gen already applies.
        // Past, LGPE and Unobtainable species are real and a Custom Game accepts them, so Caterpie can
        // turn up in a Generation 9 battle, with a trainer of an older League for one. The observation
        // therefore numbers them too (catalog.seen), but only what a generation's own games have is offered.
        const excludedKinds = ['CAP', 'Custom', 'Future'];
        const isEligibleSpecies = species => (
            species.exists &&
            !excludedKinds.includes(species.isNonstandard) &&
            !validator.ruleTable.isBannedSpecies(species) &&
            species.gen <= dex.gen &&
            !species.battleOnly &&
            !species.requiredItem &&
            !species.requiredMove &&
            (!generations.length || generations.includes(species.gen)) &&
            (!types.length || species.types.some(type => types.includes(type.toLowerCase())))
        );

        const speciesPool = dex.species.all().filter(isEligibleSpecies);
        const legalTypes = dex.types.all().filter(type => type.exists && !type.isNonstandard).map(type => type.name);
        const supportsTera = (
            dex.gen === 9 && !dex.currentMod.startsWith('champions') && !validator.ruleTable.has('terastalclause')
        ) || validator.ruleTable.has('bonustypemod');
        // Custom Game accepts any item that Showdown knows, so a Generation 4 team could hold an Ability Shield. Only the
        // items that a generation's own games have are offered: Showdown marks the others Past, Future, Unobtainable, CAP
        // or Custom. Generation 1 has no held items.
        const isEligibleItem = item => dex.gen >= 2 && item.gen <= dex.gen && !item.isNonstandard;
        const catalog = {
            species: speciesPool.filter(species => !species.isNonstandard).map(species => species.name),
            seen: { species: speciesPool.map(species => species.name) },
            aliases: {},
            moves: {},
            ability: {},
            gender: {},
            tera_type: {},
            item: dex.items.all()
                .filter(item => item.exists && isEligibleItem(item) && !validator.checkItem({ name: 'Pokemon' }, item, {}))
                .map(item => item.name),
            nature: dex.gen <= 2 ? [null] : dex.natures.all()
                .filter(nature => nature.exists && !validator.checkNature({ name: 'Pokemon' }, nature, {}))
                .map(nature => nature.name),
        };
        if (!validator.checkItem({ name: 'Pokemon' }, dex.items.get(''), {})) catalog.item.unshift(null);

        // Some clauses ban moves from a validation handler rather than a banlist, so neither
        // checkMove nor ruleTable.isBanned reports them: OHKO Clause rejects Fissure and Sleep
        // Moves Clause rejects Sleep Powder only once validateSet runs. These handlers look at the
        // move alone, so they can be evaluated once per format. Each rule is run with and without
        // the move and only the extra problems are attributed to it, which keeps complaints about
        // the deliberately incomplete stand-in set from banning everything.
        const runValidatorRule = (subformat, moves) => {
            try {
                const problems = subformat.onValidateSet.call(validator, { moves }, format, {}, {});
                return problems ? [].concat(problems) : [];
            } catch (error) {
                return null;
            }
        };
        const clauseBannedMoves = new Set();
        for (const ruleId of validator.ruleTable.keys()) {
            const subformat = dex.formats.get(ruleId);
            if (!subformat.exists || !subformat.onValidateSet) continue;
            const baseline = runValidatorRule(subformat, []);
            if (baseline === null) continue;
            for (const move of dex.moves.all()) {
                const problems = runValidatorRule(subformat, [move.id]);
                if (problems && problems.length > baseline.length) clauseBannedMoves.add(move.id);
            }
        }

        for (const species of speciesPool) {
            catalog.aliases[species.id] = species.name;
            catalog.aliases[species.name.toLowerCase()] = species.name;

            const moveIds = new Set();
            for (const learnsetData of dex.species.getFullLearnset(species.id)) {
                for (const moveId of Object.keys(learnsetData.learnset)) moveIds.add(moveId);
            }
            // getFullLearnset reports every move a species can ever learn, including ones that
            // cannot legally transfer into this generation, which the team validator then rejects
            // with "Tentacruel's move Brine can't be transferred from Gen 8 to 9". checkCanLearn
            // applies the same transfer rules the validator does. Each move is checked against a
            // fresh source set so they are judged independently rather than as one accumulating
            // set, which is what a per-move legal pool means.
            catalog.moves[species.name] = Array.from(moveIds)
                .map(moveId => dex.moves.get(moveId))
                .filter(move => (
                    move.exists && move.gen <= dex.gen &&
                    !clauseBannedMoves.has(move.id) &&
                    !validator.checkMove({ name: 'Pokemon' }, move, {}) &&
                    !validator.checkCanLearn(move, species, validator.allSources(species))
                ))
                .map(move => move.name)
                .sort((left, right) => left.localeCompare(right));

            if (dex.gen <= 2) {
                catalog.ability[species.name] = [null];
            } else {
                catalog.ability[species.name] = Array.from(new Set(Object.values(species.abilities)))
                    .map(abilityName => dex.abilities.get(abilityName))
                    .filter(ability => ability.exists && !validator.checkAbility({ name: 'Pokemon' }, ability, {}))
                    .map(ability => ability.name);
            }
            catalog.gender[species.name] = species.gender ? [species.gender] : ['M', 'F'];
            if (!supportsTera) {
                catalog.tera_type[species.name] = [null];
            } else if (species.requiredTeraType) {
                catalog.tera_type[species.name] = [species.requiredTeraType];
            } else {
                catalog.tera_type[species.name] = [species.types[0], ...legalTypes.filter(type => type !== species.types[0])];
            }
        }

        for (const param of ['moves', 'ability']) catalog.seen[param] = Array.from(new Set(Object.values(catalog[param]).flat()));
        const offered = new Set(catalog.species);
        for (const species of speciesPool) {
            catalog.moves[species.name] = catalog.moves[species.name].filter(name => !dex.moves.get(name).isNonstandard);
            if (offered.has(species.name)) continue;
            for (const param of ['moves', 'ability', 'gender', 'tera_type']) delete catalog[param][species.name];
            delete catalog.aliases[species.id];
            delete catalog.aliases[species.name.toLowerCase()];
        }

        for (const param of ['species', 'item', 'nature']) catalog[param].sort((left, right) => (left || '').localeCompare(right || ''));
        catalog.generation = dex.gen;
        console.log(JSON.stringify(catalog));
    """

    filters = {"generations": list(generations_allowed), "types": list(types_allowed)}
    result = subprocess.run(
        ["node", "-e", script, format_id, json.dumps(filters)],
        cwd=showdown_path,
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Could not resolve Pokemon Showdown parameter catalog: {message}")

    catalog = _drop_unrepresentable_species(json.loads(result.stdout))
    _CATALOG_CACHE[key] = catalog
    return catalog


@lru_cache(maxsize=None)
def _poke_env_can_represent(species: str, generation: int) -> bool:
    """Return whether poke-env can build its own view of a species from its pokedex."""
    try:
        Pokemon(species=species, gen=generation)
    except (KeyError, TypeError, ValueError):
        return False
    return True


def _drop_unrepresentable_species(catalog: dict) -> dict:
    """Remove species poke-env cannot represent from a Showdown catalog.

    Showdown and poke-env ship independent data, and where poke-env's is missing or narrower it
    can fail on missing fields, unknown types, or malformed learnset ancestry. Probe the actual
    Pokemon constructor so these failures are caught before the async task that reads the
    battle stream, so nothing surfaces the error, the battle simply stops progressing and the run
    only reports it much later as a reset that timed out. Filtering here covers both ways a species
    reaches a battle, since the design space and TeamDesigner's random teams read this one catalog.
    """
    generation = catalog["generation"]
    catalog["seen"]["species"] = [species for species in catalog["seen"]["species"] if _poke_env_can_represent(species, generation)]
    usable = [species for species in catalog["species"] if _poke_env_can_represent(species, generation)]
    if len(usable) == len(catalog["species"]):
        return catalog

    dropped = set(catalog["species"]) - set(usable)
    catalog["species"] = usable
    for param in ("moves", "ability", "gender", "tera_type"):
        for species in dropped:
            catalog[param].pop(species, None)
    catalog["aliases"] = {alias: name for alias, name in catalog["aliases"].items() if name not in dropped}
    return catalog


def get_parameter_values(
    format_id: str,
    param: str,
    showdown_path: Path,
    species: str | None = None,
    generations_allowed: tuple[int, ...] | None = None,
    types_allowed: tuple[str, ...] | None = None,
) -> list[str | None]:
    """Return cached concrete Pokemon Showdown values for a team parameter."""
    showdown_path = str(Path(showdown_path).resolve())
    generations_allowed = tuple(sorted(set(generations_allowed or ())))
    types_allowed = tuple(sorted({pokemon_type.lower() for pokemon_type in types_allowed or ()}))
    catalog = _get_parameter_catalog(format_id, showdown_path, generations_allowed, types_allowed)

    if param == "species" and species is not None:
        canonical_species = catalog["aliases"].get(species, catalog["aliases"].get(species.lower()))
        return [] if canonical_species is None else [canonical_species]
    if param in {"species", "item", "nature"}:
        return list(catalog[param])
    if param.startswith("seen_"):  # what battles can show, which is more than a design may use
        return list(catalog["seen"][param.removeprefix("seen_")])
    if param not in {"moves", "ability", "gender", "tera_type"}:
        raise ValueError(f"Unsupported Pokemon parameter: {param}")
    if species is not None:
        canonical_species = catalog["aliases"].get(species, catalog["aliases"].get(species.lower()))
        return [] if canonical_species is None else list(catalog[param][canonical_species])

    values = {value for species_values in catalog[param].values() for value in species_values}
    return sorted(values, key=lambda value: value or "")


def validate_team(format_id: str, packed_team: str, showdown_path: Path) -> None:
    """Validate a packed team with the local Pokemon Showdown installation.

    Every battle validates the team it is about to use, so this runs on a Showdown process that
    stays alive rather than one started per call: spawning Node cost about a third of a second,
    which was most of what resetting an environment spent.
    """
    from pokemon_codesign_env.team_pool import validate_team_batch

    problems = validate_team_batch(Path(showdown_path), format_id, [packed_team])[0]
    if problems:
        raise ValueError(f"Pokemon Showdown rejected the generated team: {'; '.join(problems)}")
