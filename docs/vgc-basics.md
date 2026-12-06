# VGC basics

This page explains the Pokémon terms the README uses. You don't need to play the games to follow it.

## Doubles, team preview and bring four

VGC (Video Game Championships) is the official competitive format for the Pokémon games. Battles are doubles: each side has two Pokémon on the field at once, and every Pokémon is set to level 50.

Each player has a team of up to six, and almost every team in this data has six. Before a game starts, both players see the other side's six Pokémon. That screen is **team preview**. Then each player secretly picks four of their six to use in that game, and the two they lead with.

Team preview is all this project's models see: the two sixes and who won. They don't know which four each side picked.

Two rules limit what a team can hold:

- **Species Clause**: no two Pokémon of the same species. A team can't have two Ogerpon, even with different masks.
- **Item Clause**: no two Pokémon holding the same item.

## Sets

Two copies of the same Pokémon can play very differently, because each player chooses its:

- four **moves**
- held **item**
- **ability**, from the ones that species can have
- **Tera type**: once per game, one Pokémon can Terastallize and change its type to this one
- **nature** and **EVs**, which shift its stats

Together these make up the Pokémon's **set**. Team preview shows none of it. Some of it shows up during the battle, when a Pokémon uses a move or its item or ability triggers, and the project records that in `sets.csv.gz`.

## Regulations

The list of allowed Pokémon changes every few months. Each list is a **regulation**, named by a letter. Regulation E was the one for Pokémon Scarlet and Violet in late 2023. It banned restricted legendaries (Koraidon, Miraidon and others) and mythicals (Mew and others).

## Pokémon Showdown

Pokémon Showdown is a free battle simulator that runs in the browser, and many VGC players practice there. It ran Regulation E under the format id `gen9vgc2023regulatione`.

Games on Showdown are rated ladder games, unrated games or tournament games. On the ladder, every new account starts at a rating of 1000, which goes up with wins and down with losses. Anyone can open an account, so one person can play on several.

A finished game can be saved as a public **replay**, a page that plays the battle back move by move. This project's data is 10,278 of those replays.

## Forms

Some Pokémon come in forms that play differently, and Showdown names each with a hyphen: Landorus and Landorus-Therian, or Ogerpon's four masks (Ogerpon, Ogerpon-Wellspring, Ogerpon-Hearthflame and Ogerpon-Cornerstone). The project keeps these apart. Other forms only change the look, like Vivillon's wing patterns, and the project merges them.

Team preview hides a few forms. Urshifu shows as `Urshifu-*` whether it's Single Strike or Rapid Strike, so the models treat both as one Pokémon.
