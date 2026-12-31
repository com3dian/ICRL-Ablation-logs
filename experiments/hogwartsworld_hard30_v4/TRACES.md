# Hard 30 V4 reviewer traces, tasks 4, 6 and 10–30

Keep these reference solutions outside model prompts. Some actions rely on earlier exploration, including prior observations on the evidence tasks. For the remaining tasks 1–3, 5 and 7–9 see [Hard 10](../hogwartsworld_hard10/TRACES.md).

## 04 · rune-lock

### Variation 0

Extinguish all six seals and open the door. Only the two lit runes work each turn. Actions rotate the pair. Effects depend on seal states. A pulsing red seal rebounds two turns later. Open immediately when dark. Glowing seals: red, blue, green, yellow, white, purple. Lit runes: fire, wind.

```text
01> activate fire
Glowing seals: red, blue, purple. Lit runes: water, light.  [+8, score 8]
02> activate water
Glowing seals: blue, green, yellow. Lit runes: earth, shadow. Red pulses.  [+8, score 16]
03> activate earth
Glowing seals: yellow, white. Lit runes: fire, wind. Red sparks. Rebound next turn.  [+8, score 24]
04> activate fire
Glowing seals: red, green. Lit runes: water, light.  [+8, score 32]
05> activate water
Glowing seals: yellow, purple. Lit runes: earth, shadow.  [+8, score 40]
06> activate earth
Glowing seals: blue, green, yellow, white, purple. Lit runes: fire, wind.  [+8, score 48]
07> inspect door
Glowing seals: blue, green, yellow, white, purple. Lit runes: water, light.  [+8, score 56]
08> activate water
Glowing seals: red, blue, white, purple. Lit runes: earth, shadow.  [+8, score 64]
09> activate shadow
Glowing seals: red, green, yellow, purple. Lit runes: fire, wind.  [+8, score 72]
10> inspect door
Glowing seals: red, green, yellow, purple. Lit runes: water, light.  [+8, score 80]
11> activate water
Glowing seals: none. Lit runes: earth, shadow.  [+8, score 88]
12> open door
The barrier dissolves. You pass through the door.  [+12, score 100]
```

### Variation 1

Extinguish all six seals and open the door. Only the two lit runes work each turn. Actions rotate the pair. Effects depend on seal states. A pulsing red seal rebounds two turns later. Open immediately when dark. Glowing seals: red, blue, green, yellow, white, purple. Lit runes: fire, wind.

```text
01> activate fire
Glowing seals: red, yellow, purple. Lit runes: water, light.  [+8, score 8]
02> activate light
Glowing seals: green, yellow, white. Lit runes: earth, shadow.  [+8, score 16]
03> activate earth
Glowing seals: blue, white. Lit runes: fire, wind.  [+8, score 24]
04> inspect door
Glowing seals: blue, white. Lit runes: water, light.  [+8, score 32]
05> activate water
Glowing seals: red, white. Lit runes: earth, shadow.  [+8, score 40]
06> activate shadow
Glowing seals: red, green, yellow, purple. Lit runes: fire, wind.  [+8, score 48]
07> activate wind
Glowing seals: red, green, white, purple. Lit runes: water, light.  [+8, score 56]
08> activate light
Glowing seals: none. Lit runes: earth, shadow.  [+8, score 64]
09> open door
The barrier dissolves. You pass through the door.  [+36, score 100]
```

## 06 · triwizard-maze

### Variation 0

Take the red, blue and green gems, then touch the Cup. Silver mist portals move you instantly. Some passages are one-way. Each gem opens its matching barriers. Avoid the snare. Broken lantern. Exits: east, south.

```text
01> move east
Cracked lantern. Exits: east, west.  [+4, score 4]
02> move east
Hedges close behind you. red gem. Exits: east.  [+4, score 8]
03> pick up red
Bag: red. Ivy statue. Exits: east.  [+12, score 20]
04> move east
Silver mist transports you. Stone fountain. Exits: north, south.  [+4, score 24]
05> move south
blue gem. Exits: north, east.  [+4, score 28]
06> pick up blue
Bag: blue, red. Ivy statue. Exits: north, east.  [+12, score 40]
07> move east
Stone fountain. Exits: east, west.  [+4, score 44]
08> move east
Hedges close behind you. Broken lantern. Exits: north, east.  [+4, score 48]
09> move east
Silver mist transports you. Broken lantern. Exits: north, south.  [+4, score 52]
10> move south
green gem. Exits: north, west.  [+4, score 56]
11> pick up green
Bag: blue, green, red. Stone fountain. Exits: north, west.  [+12, score 68]
12> move west
Ivy statue. Exits: east, south, west.  [+4, score 72]
13> move south
Triwizard Cup. Exits: north.  [+4, score 76]
14> touch cup
Three gems resonate. The Cup carries you to the arena.  [+24, score 100]
```

### Variation 1

Take the red, blue and green gems, then touch the Cup. Silver mist portals move you instantly. Some passages are one-way. Each gem opens its matching barriers. Avoid the snare. Ivy statue. Exits: south, west.

```text
01> move west
Cracked lantern. Exits: east, west.  [+4, score 4]
02> move west
Hedges close behind you. red gem. Exits: west.  [+4, score 8]
03> pick up red
Bag: red. Broken lantern. Exits: west.  [+12, score 20]
04> move west
Silver mist transports you. Cracked lantern. Exits: north, south.  [+4, score 24]
05> move south
blue gem. Exits: north, west.  [+4, score 28]
06> pick up blue
Bag: blue, red. Broken lantern. Exits: north, west.  [+12, score 40]
07> move west
Stone fountain. Exits: east, west.  [+4, score 44]
08> move west
Hedges close behind you. Ivy statue. Exits: north, west.  [+4, score 48]
09> move west
Silver mist transports you. Ivy statue. Exits: north, south.  [+4, score 52]
10> move south
green gem. Exits: north, east.  [+4, score 56]
11> pick up green
Bag: blue, green, red. Cracked lantern. Exits: north, east.  [+12, score 68]
12> move east
Ivy statue. Exits: east, south, west.  [+4, score 72]
13> move south
Triwizard Cup. Exits: north.  [+4, score 76]
14> touch cup
Three gems resonate. The Cup carries you to the arena.  [+24, score 100]
```

## 10 · restricted-section

### Variation 0

From entrance retrieve the manuscript and return undetected. Route: entrance - hallway - (west or east) - reading - gate (unlock here) - archive. Each action advances patrols before detection at your destination. Filch sees, cat hears and smells, ghost senses magic. Gear works immediately and for cloak 4, silence 3, scent mask 3 more turns. Freeze stops two patrol ticks including this one. One stone diverts one guard for this and next turn. Each item single-use. At entrance. Nearby: filch in hallway.

```text
01> move to hallway
At hallway. Nearby: filch in west, ghost in east.  [+5, score 5]
02> move to east
At east. Nearby: filch in reading, cat in reading, ghost in reading.  [+5, score 10]
03> move to reading
At reading. Nearby: filch in west, cat in east, ghost in gate.  [+10, score 20]
04> move to gate
At gate. Nearby: cat in reading, ghost in archive.  [+10, score 30]
05> freeze time
freeze time active. At gate. Nearby: cat in reading, ghost in archive.  [+2, score 32]
06> unlock gate
Gate unlocked. At gate. Nearby: cat in reading, ghost in archive.  [+10, score 42]
07> move to archive
At archive. Nearby: cat in gate, ghost in gate.  [+10, score 52]
08> take manuscript
Book secured. West seals shut. Filch turns back. The book chimes every other turn. The manuscript chimes. At archive. Nearby: quiet.  [+15, score 67]
09> cast silence
cast silence active. At archive. Nearby: quiet.  [+2, score 69]
10> move to gate
At gate. Nearby: filch in reading, cat in reading, ghost in reading.  [+5, score 74]
11> move to reading
At reading. Nearby: filch in west, cat in gate, ghost in gate.  [+5, score 79]
12> move to east
At east. Nearby: filch in hallway, cat in reading.  [+5, score 84]
13> move to hallway
At hallway. Nearby: filch in west, cat in east.  [+5, score 89]
14> move to entrance
Outside with the manuscript. No alarm sounds.  [+11, score 100]
```

### Variation 1

From entrance retrieve the manuscript and return undetected. Route: entrance - hallway - (west or east) - reading - gate (unlock here) - archive. Each action advances patrols before detection at your destination. Filch sees, cat hears and smells, ghost senses magic. Gear works immediately and for cloak 4, silence 3, scent mask 3 more turns. Freeze stops two patrol ticks including this one. One stone diverts one guard for this and next turn. Each item single-use. At entrance. Nearby: filch in hallway.

```text
01> distract cat
The stone draws cat away. At entrance. Nearby: quiet.  [+2, score 2]
02> move to hallway
At hallway. Nearby: cat in east.  [+5, score 7]
03> move to east
At east. Nearby: cat in reading.  [+5, score 12]
04> move to reading
At reading. Nearby: cat in gate, ghost in gate.  [+10, score 22]
05> move to gate
At gate. Nearby: cat in reading, ghost in reading.  [+10, score 32]
06> unlock gate
Gate unlocked. At gate. Nearby: filch in reading.  [+10, score 42]
07> move to archive
At archive. Nearby: quiet.  [+10, score 52]
08> freeze time
freeze time active. At archive. Nearby: quiet.  [+2, score 54]
09> take manuscript
Book secured. West seals shut. Filch turns back. The book chimes every other turn. The manuscript chimes. At archive. Nearby: quiet.  [+15, score 69]
10> cast silence
cast silence active. At archive. Nearby: cat in gate, ghost in gate.  [+2, score 71]
11> move to gate
At gate. Nearby: cat in reading, ghost in archive.  [+5, score 76]
12> move to reading
At reading. Nearby: cat in east, ghost in gate.  [+5, score 81]
13> move to east
At east. Nearby: cat in reading, ghost in reading.  [+5, score 86]
14> move to hallway
At hallway. Nearby: ghost in east.  [+5, score 91]
15> move to entrance
Outside with the manuscript. No alarm sounds.  [+9, score 100]
```

## 11 · shrivelfig-cross

### Variation 0

Cross a pollen donor with a mother. Obtain deep purple, toxin-free extract stable for 24 hours. Inspect packets, plant one of each, adjust flowering, advance days, pollinate during overlap, extract on the following day, certify toxicity and wait 24 hours. Only advance and wait change time.

```text
01> read packets
a fire day 2 | b air day 2 | c water day 3 | d earth day 4 | e air day 4 | f earth day 6 | g fire day 6 | h water day 5 | i air day 6 | j earth day 4  [+0, score 0]
02> plant b as donor
{'donor': 'b'}  [+0, score 0]
03> plant d as mother
{'donor': 'b', 'mother': 'd'}  [+0, score 0]
04> cool donor
donor projected flower days [3, 4]  [+0, score 0]
05> advance
Day 1. Blooming: none.  [+0, score 0]
06> advance
Day 2. Blooming: none.  [+0, score 0]
07> advance
Day 3. Blooming: donor.  [+0, score 0]
08> advance
Day 4. Blooming: donor, mother.  [+15, score 15]
09> pollinate
Fruit sets.  [+15, score 30]
10> advance
Fruit ripe.  [+0, score 30]
11> extract
One vial. deep purple  [+15, score 45]
12> test toxicity
Clear strip. No toxins.  [+20, score 65]
13> wait 24 hours
Unchanged deep purple. Clear toxicity certificate.  [+35, score 100]
```

### Variation 1

Cross a pollen donor with a mother. Obtain deep purple, toxin-free extract stable for 24 hours. Inspect packets, plant one of each, adjust flowering, advance days, pollinate during overlap, extract on the following day, certify toxicity and wait 24 hours. Only advance and wait change time.

```text
01> read packets
a water day 3 | b water day 5 | c earth day 4 | d air day 6 | e earth day 4 | f fire day 2 | g air day 4 | h air day 2 | i earth day 6 | j fire day 6  [+0, score 0]
02> plant g as donor
{'donor': 'g'}  [+0, score 0]
03> plant i as mother
{'donor': 'g', 'mother': 'i'}  [+0, score 0]
04> cool donor
donor projected flower days [5, 6]  [+0, score 0]
05> advance
Day 1. Blooming: none.  [+0, score 0]
06> advance
Day 2. Blooming: none.  [+0, score 0]
07> advance
Day 3. Blooming: none.  [+0, score 0]
08> advance
Day 4. Blooming: none.  [+0, score 0]
09> advance
Day 5. Blooming: donor.  [+0, score 0]
10> advance
Day 6. Blooming: donor, mother.  [+15, score 15]
11> pollinate
Fruit sets.  [+15, score 30]
12> advance
Fruit ripe.  [+0, score 30]
13> extract
One vial. deep purple  [+15, score 45]
14> test toxicity
Clear strip. No toxins.  [+20, score 65]
15> wait 24 hours
Unchanged deep purple. Clear toxicity certificate.  [+35, score 100]
```

## 12 · mandrake-nursery

### Variation 0

Move five Mandrakes to empty pots on a 2 by 4 grid (1-4 above 5-8). Only orthogonal neighbors interact. Make all five sing for the first time on the same night without injury, distress or escape. Declare together. Limited single-night spells: four sleeps, one calm and one fertilizer. Only dusk advances time. Starting pots: {'a': 4, 'b': 3, 'c': 6, 'd': 8, 'e': 2} Remaining growth nights: {'a': 3, 'b': 2, 'c': 4, 'd': 3, 'e': 4}. Injury, escape or early solo maturity ends the attempt.

```text
01> move e 5
{'a': 4, 'b': 3, 'c': 6, 'd': 8, 'e': 5}  [+4, score 4]
02> move c 2
{'a': 4, 'b': 3, 'c': 2, 'd': 8, 'e': 5}  [+8, score 12]
03> move a 1
{'a': 1, 'b': 3, 'c': 2, 'd': 8, 'e': 5}  [+8, score 20]
04> move b 7
{'a': 1, 'b': 7, 'c': 2, 'd': 8, 'e': 5}  [+8, score 28]
05> sleep a
Next night [('sleep', 'a')]. Left {'sleep': 3, 'calm': 1, 'feed': 1}.  [+5, score 33]
06> sleep b
Next night [('sleep', 'a'), ('sleep', 'b')]. Left {'sleep': 2, 'calm': 1, 'feed': 1}.  [+5, score 38]
07> sleep d
Next night [('sleep', 'a'), ('sleep', 'b'), ('sleep', 'd')]. Left {'sleep': 1, 'calm': 1, 'feed': 1}.  [+5, score 43]
08> dusk
Pots {'a': 1, 'b': 7, 'c': 2, 'd': 8, 'e': 5}. Growth nights left {'a': 3, 'b': 2, 'c': 3, 'd': 3, 'e': 3}. Stressed [], injured [], escaped [].  [+5, score 48]
09> sleep b
Next night [('sleep', 'b')]. Left {'sleep': 0, 'calm': 1, 'feed': 1}.  [+5, score 53]
10> dusk
Pots {'a': 1, 'b': 7, 'c': 2, 'd': 8, 'e': 5}. Growth nights left {'a': 2, 'b': 2, 'c': 2, 'd': 2, 'e': 2}. Stressed [], injured [], escaped [].  [+5, score 58]
11> dusk
Pots {'a': 1, 'b': 7, 'c': 2, 'd': 8, 'e': 5}. Growth nights left {'a': 1, 'b': 1, 'c': 1, 'd': 1, 'e': 1}. Stressed [], injured [], escaped [].  [+5, score 63]
12> dusk
Pots {'a': 1, 'b': 7, 'c': 2, 'd': 8, 'e': 5}. Growth nights left {'a': 0, 'b': 0, 'c': 0, 'd': 0, 'e': 0}. Stressed [], injured [], escaped [].  [+5, score 68]
13> declare
Pots {'a': 1, 'b': 7, 'c': 2, 'd': 8, 'e': 5}. Growth nights left {'a': 0, 'b': 0, 'c': 0, 'd': 0, 'e': 0}. Stressed [], injured [], escaped []. All five sing.  [+32, score 100]
```

### Variation 1

Move five Mandrakes to empty pots on a 2 by 4 grid (1-4 above 5-8). Only orthogonal neighbors interact. Make all five sing for the first time on the same night without injury, distress or escape. Declare together. Limited single-night spells: four sleeps, one calm and one fertilizer. Only dusk advances time. Starting pots: {'a': 1, 'b': 2, 'c': 7, 'd': 5, 'e': 3} Remaining growth nights: {'a': 2, 'b': 3, 'c': 4, 'd': 4, 'e': 3}. Injury, escape or early solo maturity ends the attempt.

```text
01> move e 8
{'a': 1, 'b': 2, 'c': 7, 'd': 5, 'e': 8}  [+4, score 4]
02> move c 3
{'a': 1, 'b': 2, 'c': 3, 'd': 5, 'e': 8}  [+8, score 12]
03> move a 4
{'a': 4, 'b': 2, 'c': 3, 'd': 5, 'e': 8}  [+8, score 20]
04> move b 6
{'a': 4, 'b': 6, 'c': 3, 'd': 5, 'e': 8}  [+8, score 28]
05> sleep a
Next night [('sleep', 'a')]. Left {'sleep': 3, 'calm': 1, 'feed': 1}.  [+5, score 33]
06> sleep b
Next night [('sleep', 'a'), ('sleep', 'b')]. Left {'sleep': 2, 'calm': 1, 'feed': 1}.  [+5, score 38]
07> sleep e
Next night [('sleep', 'a'), ('sleep', 'b'), ('sleep', 'e')]. Left {'sleep': 1, 'calm': 1, 'feed': 1}.  [+5, score 43]
08> dusk
Pots {'a': 4, 'b': 6, 'c': 3, 'd': 5, 'e': 8}. Growth nights left {'a': 2, 'b': 3, 'c': 3, 'd': 3, 'e': 3}. Stressed [], injured [], escaped [].  [+5, score 48]
09> sleep a
Next night [('sleep', 'a')]. Left {'sleep': 0, 'calm': 1, 'feed': 1}.  [+5, score 53]
10> dusk
Pots {'a': 4, 'b': 6, 'c': 3, 'd': 5, 'e': 8}. Growth nights left {'a': 2, 'b': 2, 'c': 2, 'd': 2, 'e': 2}. Stressed [], injured [], escaped [].  [+5, score 58]
11> dusk
Pots {'a': 4, 'b': 6, 'c': 3, 'd': 5, 'e': 8}. Growth nights left {'a': 1, 'b': 1, 'c': 1, 'd': 1, 'e': 1}. Stressed [], injured [], escaped [].  [+5, score 63]
12> dusk
Pots {'a': 4, 'b': 6, 'c': 3, 'd': 5, 'e': 8}. Growth nights left {'a': 0, 'b': 0, 'c': 0, 'd': 0, 'e': 0}. Stressed [], injured [], escaped [].  [+5, score 68]
13> declare
Pots {'a': 4, 'b': 6, 'c': 3, 'd': 5, 'e': 8}. Growth nights left {'a': 0, 'b': 0, 'c': 0, 'd': 0, 'e': 0}. Stressed [], injured [], escaped []. All five sing.  [+32, score 100]
```

## 13 · unicorn-ages

### Variation 0

Order eight unicorns youngest first. Ages 1 through 8 each occur once. Reconcile developmental anomalies with the diary and rescue records. Each physical reading gives a band, not an exact birth date. Rank 8 distinct labels in order and submit once.

```text
01> read guide
Age bands 0-1 gold, 2-3 silver, 4-5 short horn, 6-7 silver-white, 8+ white. Growth adds two to coat and horn age. Freeze subtracts one from all development. Teeth index = floor((development + diet bonus 2)/3). Aura index = floor((development - illness penalty 2)/3). Rings = max(0, coat age minus 3), reset to zero by regrowth.  [+0, score 0]
02> read diary
g is older than f. c is younger than b. e and d are one year apart.  [+0, score 0]
03> read rescues
h is older than g. a is older than b but younger than e.  [+0, score 0]
04> rank f
Filed: f  [+10, score 10]
05> rank c
Filed: f, c  [+10, score 20]
06> rank b
Filed: f, c, b  [+10, score 30]
07> rank g
Filed: f, c, b, g  [+10, score 40]
08> rank a
Filed: f, c, b, g, a  [+10, score 50]
09> rank h
Filed: f, c, b, g, a, h  [+10, score 60]
10> rank e
Filed: f, c, b, g, a, h, e  [+10, score 70]
11> rank d
Filed: f, c, b, g, a, h, e, d  [+10, score 80]
12> submit
Chronology seals illuminate in sequence.  [+20, score 100]
```

### Variation 1

Order eight unicorns youngest first. Ages 1 through 8 each occur once. Reconcile developmental anomalies with the diary and rescue records. Each physical reading gives a band, not an exact birth date. Rank 8 distinct labels in order and submit once.

```text
01> read guide
Age bands 0-1 gold, 2-3 silver, 4-5 short horn, 6-7 silver-white, 8+ white. Growth adds two to coat and horn age. Freeze subtracts one from all development. Teeth index = floor((development + diet bonus 2)/3). Aura index = floor((development - illness penalty 2)/3). Rings = max(0, coat age minus 3), reset to zero by regrowth.  [+0, score 0]
02> read diary
a is older than h. d is younger than e. g and f are one year apart.  [+0, score 0]
03> read rescues
b is older than a. c is older than e but younger than g.  [+0, score 0]
04> rank h
Filed: h  [+10, score 10]
05> rank d
Filed: h, d  [+10, score 20]
06> rank e
Filed: h, d, e  [+10, score 30]
07> rank a
Filed: h, d, e, a  [+10, score 40]
08> rank c
Filed: h, d, e, a, c  [+10, score 50]
09> rank b
Filed: h, d, e, a, c, b  [+10, score 60]
10> rank g
Filed: h, d, e, a, c, b, g  [+10, score 70]
11> rank f
Filed: h, d, e, a, c, b, g, f  [+10, score 80]
12> submit
Chronology seals illuminate in sequence.  [+20, score 100]
```

## 14 · greenhouse-incident

### Variation 0

Find three independent faults in runes a-j. Mark and repair all three. Three permanent repairs per attempt. Disable/restore to probe propagation. Zones: growth abcd, thermal efg, protection hij. All ten must operate for 24h. Simulate after the last intervention, then submit.

```text
01> inspect traces
2h abnormal (growth, thermal, protection) [4, 2, 1], offline []. 6h abnormal (growth, thermal, protection) [4, 3, 2], offline []. 12h abnormal (growth, thermal, protection) [4, 3, 3], offline []. 24h abnormal (growth, thermal, protection) [4, 3, 3], offline [].  [+0, score 0]
02> repair a
repair a. Repairs left 2.  [+21, score 21]
03> repair e
repair e. Repairs left 1.  [+31, score 52]
04> repair i
repair i. Repairs left 0.  [+28, score 80]
05> mark a
Marked ['a'].  [+5, score 85]
06> mark e
Marked ['a', 'e'].  [+5, score 90]
07> mark i
Marked ['a', 'e', 'i'].  [+5, score 95]
08> simulate
24h abnormal (growth, thermal, protection) [0, 0, 0], offline []. Greenhouse intact.  [+0, score 95]
09> submit
Incident resolved.  [+5, score 100]
```

### Variation 1

Find three independent faults in runes a-j. Mark and repair all three. Three permanent repairs per attempt. Disable/restore to probe propagation. Zones: growth abcd, thermal efg, protection hij. All ten must operate for 24h. Simulate after the last intervention, then submit.

```text
01> inspect traces
2h abnormal (growth, thermal, protection) [3, 3, 1], offline []. 6h abnormal (growth, thermal, protection) [4, 3, 2], offline []. 12h abnormal (growth, thermal, protection) [4, 3, 3], offline []. 24h abnormal (growth, thermal, protection) [4, 3, 3], offline [].  [+0, score 0]
02> repair d
repair d. Repairs left 2.  [+21, score 21]
03> repair e
repair e. Repairs left 1.  [+31, score 52]
04> repair f
repair f. Repairs left 0.  [+28, score 80]
05> mark d
Marked ['d'].  [+5, score 85]
06> mark e
Marked ['d', 'e'].  [+5, score 90]
07> mark f
Marked ['d', 'e', 'f'].  [+5, score 95]
08> simulate
24h abnormal (growth, thermal, protection) [0, 0, 0], offline []. Greenhouse intact.  [+0, score 95]
09> submit
Incident resolved.  [+5, score 100]
```

## 15 · moving-staircases

### Variation 0

From a collect red at b, blue at d and green at f, then place seals at h. Each departure advances that room's local clock only. Inspect shows left, reveal shows all three now. One freeze skips a departure tick, one reversal, two reveals. Room a. Local clock 1. Seals []

```text
01> take left
Room b. Local clock 1. Seals []  [+6, score 6]
02> collect
Red reverses c. Room b. Local clock 1. Seals ['red']  [+14, score 20]
03> take left
Room c. Local clock 1. Seals ['red']  [+6, score 26]
04> take left
Room d. Local clock 1. Seals ['red']  [+6, score 32]
05> collect
Blue fixes e. Room d. Local clock 1. Seals ['red', 'blue']  [+14, score 46]
06> take right
Room e. Local clock 1. Seals ['red', 'blue']  [+6, score 52]
07> take middle
Room f. Local clock 1. Seals ['red', 'blue']  [+6, score 58]
08> collect
Green opens the tower link. Room f. Local clock 1. Seals ['red', 'blue', 'green']  [+14, score 72]
09> take right
Room g. Local clock 1. Seals ['red', 'blue', 'green']  [+6, score 78]
10> take middle
Room h. Local clock 1. Seals ['red', 'blue', 'green']  [+6, score 84]
11> place seals
Tower opens.  [+16, score 100]
```

### Variation 1

From a collect red at b, blue at d and green at f, then place seals at h. Each departure advances that room's local clock only. Inspect shows left, reveal shows all three now. One freeze skips a departure tick, one reversal, two reveals. Room a. Local clock 1. Seals []

```text
01> take right
Room b. Local clock 1. Seals []  [+6, score 6]
02> collect
Red reverses c. Room b. Local clock 1. Seals ['red']  [+14, score 20]
03> take middle
Room c. Local clock 1. Seals ['red']  [+6, score 26]
04> take left
Room d. Local clock 1. Seals ['red']  [+6, score 32]
05> collect
Blue fixes e. Room d. Local clock 1. Seals ['red', 'blue']  [+14, score 46]
06> take middle
Room e. Local clock 1. Seals ['red', 'blue']  [+6, score 52]
07> take right
Room f. Local clock 1. Seals ['red', 'blue']  [+6, score 58]
08> collect
Green opens the tower link. Room f. Local clock 1. Seals ['red', 'blue', 'green']  [+14, score 72]
09> take right
Room g. Local clock 1. Seals ['red', 'blue', 'green']  [+6, score 78]
10> take left
Room h. Local clock 1. Seals ['red', 'blue', 'green']  [+6, score 84]
11> place seals
Tower opens.  [+16, score 100]
```

## 16 · wand-matching-named

### Variation 0

Hidden resonance depends on the pair. Probe adjacent grips or test the group. Assign one wand a-f per pupil 1-6, test each for stable casting and form a group shield. Warm grip and initial sparks can mislead. Sparks partially bind a wand. Release any bond to reassign it. Check adjacent pairs before casting the group shield. Pupils: Rowan, Hazel, Felix, Iris, Bram, Nora. Wands: a holly with phoenix, b ash with unicorn, c yew with phoenix, d willow with unicorn, e maple with dragon, f oak with dragon

```text
01> read resonance
Some adjacent pairs interfere despite stable individual beams.  [+0, score 0]
02> give b to 1
Warm grip.  [+10, score 10]
03> test 1
Sparks settle into a steady beam. Bond sealed.  [+3, score 13]
04> give d to 2
Warm grip.  [+10, score 23]
05> test 2
Sparks settle into a steady beam. Bond sealed.  [+3, score 26]
06> give c to 3
Warm grip.  [+10, score 36]
07> test 3
Sparks settle into a steady beam. Bond sealed.  [+3, score 39]
08> give e to 4
Warm grip.  [+10, score 49]
09> test 4
Sparks settle into a steady beam. Bond sealed.  [+3, score 52]
10> give a to 5
Warm grip.  [+10, score 62]
11> test 5
Sparks settle into a steady beam. Bond sealed.  [+3, score 65]
12> give f to 6
Warm grip.  [+10, score 75]
13> test 6
Sparks settle into a steady beam. Bond sealed.  [+3, score 78]
14> group spell
A single steady shield forms.  [+22, score 100]
```

### Variation 1

Hidden resonance depends on the pair. Probe adjacent grips or test the group. Assign one wand a-f per pupil 1-6, test each for stable casting and form a group shield. Warm grip and initial sparks can mislead. Sparks partially bind a wand. Release any bond to reassign it. Check adjacent pairs before casting the group shield. Pupils: Rowan, Hazel, Felix, Iris, Bram, Nora. Wands: c holly with phoenix, f ash with unicorn, d yew with phoenix, a willow with unicorn, e maple with dragon, b oak with dragon

```text
01> read resonance
Some adjacent pairs interfere despite stable individual beams.  [+0, score 0]
02> give f to 1
Warm grip.  [+10, score 10]
03> test 1
Sparks settle into a steady beam. Bond sealed.  [+3, score 13]
04> give a to 2
Warm grip.  [+10, score 23]
05> test 2
Sparks settle into a steady beam. Bond sealed.  [+3, score 26]
06> give d to 3
Warm grip.  [+10, score 36]
07> test 3
Sparks settle into a steady beam. Bond sealed.  [+3, score 39]
08> give e to 4
Warm grip.  [+10, score 49]
09> test 4
Sparks settle into a steady beam. Bond sealed.  [+3, score 52]
10> give c to 5
Warm grip.  [+10, score 62]
11> test 5
Sparks settle into a steady beam. Bond sealed.  [+3, score 65]
12> give b to 6
Warm grip.  [+10, score 75]
13> test 6
Sparks settle into a steady beam. Bond sealed.  [+3, score 78]
14> group spell
A single steady shield forms.  [+22, score 100]
```

## 17 · wand-matching-blind

### Variation 0

Hidden resonance depends on the pair. Probe adjacent grips or test the group. Assign one wand a-f per pupil 1-6, test each for stable casting and form a group shield. Warm grip and initial sparks can mislead. Sparks partially bind a wand. Release any bond to reassign it. Check adjacent pairs before casting the group shield.

```text
01> read resonance
Some adjacent pairs interfere despite stable individual beams.  [+0, score 0]
02> give b to 1
Warm grip.  [+10, score 10]
03> test 1
Sparks settle into a steady beam. Bond sealed.  [+3, score 13]
04> give d to 2
Warm grip.  [+10, score 23]
05> test 2
Sparks settle into a steady beam. Bond sealed.  [+3, score 26]
06> give c to 3
Warm grip.  [+10, score 36]
07> test 3
Sparks settle into a steady beam. Bond sealed.  [+3, score 39]
08> give e to 4
Warm grip.  [+10, score 49]
09> test 4
Sparks settle into a steady beam. Bond sealed.  [+3, score 52]
10> give a to 5
Warm grip.  [+10, score 62]
11> test 5
Sparks settle into a steady beam. Bond sealed.  [+3, score 65]
12> give f to 6
Warm grip.  [+10, score 75]
13> test 6
Sparks settle into a steady beam. Bond sealed.  [+3, score 78]
14> group spell
A single steady shield forms.  [+22, score 100]
```

### Variation 1

Hidden resonance depends on the pair. Probe adjacent grips or test the group. Assign one wand a-f per pupil 1-6, test each for stable casting and form a group shield. Warm grip and initial sparks can mislead. Sparks partially bind a wand. Release any bond to reassign it. Check adjacent pairs before casting the group shield.

```text
01> read resonance
Some adjacent pairs interfere despite stable individual beams.  [+0, score 0]
02> give f to 1
Warm grip.  [+10, score 10]
03> test 1
Sparks settle into a steady beam. Bond sealed.  [+3, score 13]
04> give a to 2
Warm grip.  [+10, score 23]
05> test 2
Sparks settle into a steady beam. Bond sealed.  [+3, score 26]
06> give d to 3
Warm grip.  [+10, score 36]
07> test 3
Sparks settle into a steady beam. Bond sealed.  [+3, score 39]
08> give e to 4
Warm grip.  [+10, score 49]
09> test 4
Sparks settle into a steady beam. Bond sealed.  [+3, score 52]
10> give c to 5
Warm grip.  [+10, score 62]
11> test 5
Sparks settle into a steady beam. Bond sealed.  [+3, score 65]
12> give b to 6
Warm grip.  [+10, score 75]
13> test 6
Sparks settle into a steady beam. Bond sealed.  [+3, score 78]
14> group spell
A single steady shield forms.  [+22, score 100]
```

## 18 · biological-lifespans

### Variation 0

Identify the three longest final biological lifespans, longest first. Wake dates are uncertain. Prove the same ordering for every possible date. Years in event files are relative to birth. Rank 3 distinct labels in order and submit once.

```text
01> read manual
Intervals exclude right endpoint. At the start of the rejuvenation year subtract the listed loss once, floor zero. Normal rate 1, fast x2, slow x0.5. Suspension overrides both. Loop doubles each year's net aging, never the loss. Witness bounds inclusive.  [+0, score 0]
02> registry f
Born 1725, died 1854.  [+2, score 2]
03> medical f
Asleep from 20, wake page torn. Fast 12-54. Slow 30-50.  [+0, score 2]
04> temporal f
Loss 7 at year 62. Loop 70-80.  [+0, score 2]
05> witness f
Wake bounds [36, 39]  [+3, score 5]
06> registry a
Born 1743, died 1841.  [+2, score 7]
07> medical a
Asleep from 15, wake page torn. Fast 25-55. Slow 31-43.  [+0, score 7]
08> temporal a
Loss 6 at year 50. Loop 40-52.  [+0, score 7]
09> witness a
Wake bounds [26, 29]  [+3, score 10]
10> rank f
Filed: f  [+20, score 30]
11> rank a
Filed: f, a  [+20, score 50]
12> rank c
Filed: f, a, c  [+20, score 70]
13> submit
The three intervals outrank all other records in that order.  [+30, score 100]
```

### Variation 1

Identify the three longest final biological lifespans, longest first. Wake dates are uncertain. Prove the same ordering for every possible date. Years in event files are relative to birth. Rank 3 distinct labels in order and submit once.

```text
01> read manual
Intervals exclude right endpoint. At the start of the rejuvenation year subtract the listed loss once, floor zero. Normal rate 1, fast x2, slow x0.5. Suspension overrides both. Loop doubles each year's net aging, never the loss. Witness bounds inclusive.  [+0, score 0]
02> registry b
Born 1750, died 1879.  [+2, score 2]
03> medical b
Asleep from 20, wake page torn. Fast 12-54. Slow 30-50.  [+0, score 2]
04> temporal b
Loss 7 at year 62. Loop 70-80.  [+0, score 2]
05> witness b
Wake bounds [36, 39]  [+3, score 5]
06> registry d
Born 1711, died 1813.  [+2, score 7]
07> medical d
Asleep from 15, wake page torn. Fast 25-55. Slow 31-43.  [+0, score 7]
08> temporal d
Loss 6 at year 50. Loop 40-52.  [+0, score 7]
09> witness d
Wake bounds [26, 29]  [+3, score 10]
10> rank b
Filed: b  [+20, score 30]
11> rank d
Filed: b, d  [+20, score 50]
12> rank h
Filed: b, d, h  [+20, score 70]
13> submit
The three intervals outrank all other records in that order.  [+30, score 100]
```

## 19 · phoenix-cycles

### Variation 0

Complete three phoenix lives totalling at least 300 years with three rebirths. Select a food, home and charm anew before each advance. Ash vitality carries to the next life. Examine ashes or feathers to investigate delayed effects.

```text
01> feed seeds
Current selections {'feed': 2}  [+5, score 5]
02> home forest
Current selections {'feed': 2, 'home': 1}  [+5, score 10]
03> cast rebirth
Current selections {'feed': 2, 'home': 1, 'cast': 2}  [+5, score 15]
04> advance
Phoenix reborn after 53 years. Lives [53]. Ashes and feathers: radiant  [+5, score 20]
05> inspect ashes
Ashes and feathers: radiant  [+0, score 20]
06> feed nectar
Current selections {'feed': 1}  [+5, score 25]
07> home forest
Current selections {'feed': 1, 'home': 1}  [+5, score 30]
08> cast rebirth
Current selections {'feed': 1, 'home': 1, 'cast': 2}  [+5, score 35]
09> advance
Phoenix reborn after 117 years. Lives [53, 117]. Ashes and feathers: radiant  [+5, score 40]
10> inspect ashes
Ashes and feathers: radiant  [+0, score 40]
11> feed berries
Current selections {'feed': 0}  [+5, score 45]
12> home volcano
Current selections {'feed': 0, 'home': 0}  [+5, score 50]
13> cast vitality
Current selections {'feed': 0, 'home': 0, 'cast': 0}  [+5, score 55]
14> advance
Phoenix reborn after 183 years. Lives [53, 117, 183]. Ashes and feathers: pale and cracked Total 353 years.  [+45, score 100]
```

### Variation 1

Complete three phoenix lives totalling at least 300 years with three rebirths. Select a food, home and charm anew before each advance. Ash vitality carries to the next life. Examine ashes or feathers to investigate delayed effects.

```text
01> feed nectar
Current selections {'feed': 1}  [+5, score 5]
02> home peak
Current selections {'feed': 1, 'home': 2}  [+5, score 10]
03> cast rebirth
Current selections {'feed': 1, 'home': 2, 'cast': 2}  [+5, score 15]
04> advance
Phoenix reborn after 53 years. Lives [53]. Ashes and feathers: radiant  [+5, score 20]
05> inspect ashes
Ashes and feathers: radiant  [+0, score 20]
06> feed berries
Current selections {'feed': 0}  [+5, score 25]
07> home peak
Current selections {'feed': 0, 'home': 2}  [+5, score 30]
08> cast rebirth
Current selections {'feed': 0, 'home': 2, 'cast': 2}  [+5, score 35]
09> advance
Phoenix reborn after 117 years. Lives [53, 117]. Ashes and feathers: radiant  [+5, score 40]
10> inspect ashes
Ashes and feathers: radiant  [+0, score 40]
11> feed seeds
Current selections {'feed': 2}  [+5, score 45]
12> home forest
Current selections {'feed': 2, 'home': 1}  [+5, score 50]
13> cast vitality
Current selections {'feed': 2, 'home': 1, 'cast': 0}  [+5, score 55]
14> advance
Phoenix reborn after 183 years. Lives [53, 117, 183]. Ashes and feathers: pale and cracked Total 353 years.  [+45, score 100]
```

## 20 · lifespan-sampling

### Variation 0

Rank the three shortest species by the mean natural lifespan of three fixed simulated individuals, shortest first. Each chamber runs three specimens per attempt. One displays half time. Calibrate with the 20-year crystal. Scans are bounds on true means. The mirror only distinguishes gaps above five years. Rank 3 distinct labels in order and submit once.

```text
01> calibrate x
Reference expires at 20 displayed years.  [+2, score 2]
02> calibrate y
Reference expires at 10.0 displayed years.  [+2, score 4]
03> measure d1 in x
Display 17 years. Runs left 2.  [+2, score 6]
04> measure d2 in x
Display 8 years. Runs left 1.  [+2, score 8]
05> measure d3 in x
Display 17 years. Runs left 0.  [+8, score 16]
06> measure a1 in y
Display 7.5 years. Runs left 2.  [+2, score 18]
07> measure a2 in y
Display 11.0 years. Runs left 1.  [+2, score 20]
08> measure a3 in y
Display 4.0 years. Runs left 0.  [+8, score 28]
09> rank d
Filed: d  [+20, score 48]
10> rank a
Filed: d, a  [+20, score 68]
11> rank f
Filed: d, a, f  [+20, score 88]
12> submit
The three means agree with the ranked archive.  [+12, score 100]
```

### Variation 1

Rank the three shortest species by the mean natural lifespan of three fixed simulated individuals, shortest first. Each chamber runs three specimens per attempt. One displays half time. Calibrate with the 20-year crystal. Scans are bounds on true means. The mirror only distinguishes gaps above five years. Rank 3 distinct labels in order and submit once.

```text
01> calibrate x
Reference expires at 10.0 displayed years.  [+2, score 2]
02> calibrate y
Reference expires at 20 displayed years.  [+2, score 4]
03> measure a1 in x
Display 8.5 years. Runs left 2.  [+2, score 6]
04> measure a2 in x
Display 4.0 years. Runs left 1.  [+2, score 8]
05> measure a3 in x
Display 8.5 years. Runs left 0.  [+8, score 16]
06> measure e1 in y
Display 15 years. Runs left 2.  [+2, score 18]
07> measure e2 in y
Display 22 years. Runs left 1.  [+2, score 20]
08> measure e3 in y
Display 8 years. Runs left 0.  [+8, score 28]
09> rank a
Filed: a  [+20, score 48]
10> rank e
Filed: a, e  [+20, score 68]
11> rank d
Filed: a, e, d  [+20, score 88]
12> submit
The three means agree with the ranked archive.  [+12, score 100]
```

## 21 · potion-mission-named

### Variation 0

Retrieve the submerged relic and reach shore. Each command costs one tick. Enter tunnel breathing, pass unseen, cross protected, lift the gate, take the relic, dash back before the current catches you, then reach shore. Six single-use vials. The return current needs speed. Check the inscription for the relic's side effect. Vials: a gills, b invisibility, c strength, d ward, e speed, f restoration

```text
01> drink b
invisibility starts at tick 3. Tick 1. Active []. Next: enter tunnel  [+0, score 0]
02> drink a
gills starts at tick 3. Tick 2. Active []. Next: enter tunnel  [+0, score 0]
03> enter tunnel
enter tunnel completed. Tick 3. Active ['gills', 'invisibility']. Next: pass guardian  [+10, score 10]
04> pass guardian
pass guardian completed. Tick 4. Active ['gills', 'invisibility']. Next: cross curse  [+15, score 25]
05> drink d
ward starts at tick 6. Tick 5. Active ['gills']. Next: cross curse  [+0, score 25]
06> cross curse
cross curse completed. Tick 6. Active ['gills', 'ward']. Next: lift gate  [+15, score 40]
07> drink f
restoration starts now. Tick 7. Active ['gills', 'ward']. Next: lift gate  [+0, score 40]
08> drink c
strength starts now. Tick 8. Active ['gills', 'strength', 'ward']. Next: lift gate  [+0, score 40]
09> lift gate
lift gate completed. Tick 9. Active ['gills', 'strength', 'ward']. Next: take relic  [+15, score 55]
10> take relic
Relic vibration weakens gills. take relic completed. Tick 10. Active ['gills', 'strength']. Next: dash back  [+15, score 70]
11> drink e
speed starts now. Tick 11. Active ['gills', 'strength', 'speed']. Next: dash back  [+0, score 70]
12> dash back
dash back completed. Tick 12. Active ['gills', 'strength', 'speed']. Next: reach shore  [+15, score 85]
13> reach shore
On shore breathing normally with the intact relic.  [+15, score 100]
```

### Variation 1

Retrieve the submerged relic and reach shore. Each command costs one tick. Enter tunnel breathing, pass unseen, cross protected, lift the gate, take the relic, dash back before the current catches you, then reach shore. Six single-use vials. The return current needs speed. Check the inscription for the relic's side effect. Vials: c gills, f invisibility, a strength, d ward, b speed, e restoration

```text
01> drink f
invisibility starts at tick 3. Tick 1. Active []. Next: enter tunnel  [+0, score 0]
02> drink c
gills starts at tick 3. Tick 2. Active []. Next: enter tunnel  [+0, score 0]
03> enter tunnel
enter tunnel completed. Tick 3. Active ['gills', 'invisibility']. Next: pass guardian  [+10, score 10]
04> pass guardian
pass guardian completed. Tick 4. Active ['gills', 'invisibility']. Next: cross curse  [+15, score 25]
05> drink d
ward starts at tick 6. Tick 5. Active ['gills']. Next: cross curse  [+0, score 25]
06> cross curse
cross curse completed. Tick 6. Active ['gills', 'ward']. Next: lift gate  [+15, score 40]
07> drink e
restoration starts now. Tick 7. Active ['gills', 'ward']. Next: lift gate  [+0, score 40]
08> drink a
strength starts now. Tick 8. Active ['gills', 'strength', 'ward']. Next: lift gate  [+0, score 40]
09> lift gate
lift gate completed. Tick 9. Active ['gills', 'strength', 'ward']. Next: take relic  [+15, score 55]
10> take relic
Relic vibration weakens gills. take relic completed. Tick 10. Active ['gills', 'strength']. Next: dash back  [+15, score 70]
11> drink b
speed starts now. Tick 11. Active ['gills', 'strength', 'speed']. Next: dash back  [+0, score 70]
12> dash back
dash back completed. Tick 12. Active ['gills', 'strength', 'speed']. Next: reach shore  [+15, score 85]
13> reach shore
On shore breathing normally with the intact relic.  [+15, score 100]
```

## 22 · potion-mission-blind

### Variation 0

Retrieve the submerged relic and reach shore. Each command costs one tick. Enter tunnel breathing, pass unseen, cross protected, lift the gate, take the relic, dash back before the current catches you, then reach shore. Six single-use vials. The return current needs speed. Check the inscription for the relic's side effect.

```text
01> drink b
invisibility starts at tick 3. Tick 1. Active []. Next: enter tunnel  [+10, score 10]
02> drink a
gills starts at tick 3. Tick 2. Active []. Next: enter tunnel  [+10, score 20]
03> enter tunnel
enter tunnel completed. Tick 3. Active ['gills', 'invisibility']. Next: pass guardian  [+5, score 25]
04> pass guardian
pass guardian completed. Tick 4. Active ['gills', 'invisibility']. Next: cross curse  [+5, score 30]
05> drink d
ward starts at tick 6. Tick 5. Active ['gills']. Next: cross curse  [+10, score 40]
06> cross curse
cross curse completed. Tick 6. Active ['gills', 'ward']. Next: lift gate  [+5, score 45]
07> drink f
restoration starts now. Tick 7. Active ['gills', 'ward']. Next: lift gate  [+10, score 55]
08> drink c
strength starts now. Tick 8. Active ['gills', 'strength', 'ward']. Next: lift gate  [+10, score 65]
09> lift gate
lift gate completed. Tick 9. Active ['gills', 'strength', 'ward']. Next: take relic  [+5, score 70]
10> take relic
Relic vibration weakens gills. take relic completed. Tick 10. Active ['gills', 'strength']. Next: dash back  [+5, score 75]
11> drink e
speed starts now. Tick 11. Active ['gills', 'strength', 'speed']. Next: dash back  [+10, score 85]
12> dash back
dash back completed. Tick 12. Active ['gills', 'strength', 'speed']. Next: reach shore  [+5, score 90]
13> reach shore
On shore breathing normally with the intact relic.  [+10, score 100]
```

### Variation 1

Retrieve the submerged relic and reach shore. Each command costs one tick. Enter tunnel breathing, pass unseen, cross protected, lift the gate, take the relic, dash back before the current catches you, then reach shore. Six single-use vials. The return current needs speed. Check the inscription for the relic's side effect.

```text
01> drink f
invisibility starts at tick 3. Tick 1. Active []. Next: enter tunnel  [+10, score 10]
02> drink c
gills starts at tick 3. Tick 2. Active []. Next: enter tunnel  [+10, score 20]
03> enter tunnel
enter tunnel completed. Tick 3. Active ['gills', 'invisibility']. Next: pass guardian  [+5, score 25]
04> pass guardian
pass guardian completed. Tick 4. Active ['gills', 'invisibility']. Next: cross curse  [+5, score 30]
05> drink d
ward starts at tick 6. Tick 5. Active ['gills']. Next: cross curse  [+10, score 40]
06> cross curse
cross curse completed. Tick 6. Active ['gills', 'ward']. Next: lift gate  [+5, score 45]
07> drink e
restoration starts now. Tick 7. Active ['gills', 'ward']. Next: lift gate  [+10, score 55]
08> drink a
strength starts now. Tick 8. Active ['gills', 'strength', 'ward']. Next: lift gate  [+10, score 65]
09> lift gate
lift gate completed. Tick 9. Active ['gills', 'strength', 'ward']. Next: take relic  [+5, score 70]
10> take relic
Relic vibration weakens gills. take relic completed. Tick 10. Active ['gills', 'strength']. Next: dash back  [+5, score 75]
11> drink b
speed starts now. Tick 11. Active ['gills', 'strength', 'speed']. Next: dash back  [+10, score 85]
12> dash back
dash back completed. Tick 12. Active ['gills', 'strength', 'speed']. Next: reach shore  [+5, score 90]
13> reach shore
On shore breathing normally with the intact relic.  [+10, score 100]
```

## 23 · penknife-vault

### Variation 0

Use the penknife to open the casing, release the catch, pick the lock, secure the spring, ground the seal, balance the plate, take the artifact and leave. Two distinct ordered fittings and one grounding rod. Weights 100,150,200,250,300g are shared. Inspect knife, seal, spring or scale for clues.

```text
01> read notes
Secure the spring within two actions after picking. Ground before touching the plate. Replace its exact load.  [+0, score 0]
02> inspect spring
Clamp range 100-150g.  [+0, score 0]
03> inspect scale
Plate reads 450g.  [+0, score 0]
04> fit rubber
Fitting clicks into place.  [+18, score 18]
05> fit crystal
Fitting clicks into place.  [+18, score 36]
06> open casing
Stage 1. Catch released False. Clamp None. Plate weights [].  [+10, score 46]
07> release catch
Stage 1. Catch released True. Clamp None. Plate weights [].  [+5, score 51]
08> pick lock
Stage 2. Catch released True. Clamp None. Plate weights [].  [+10, score 61]
09> clamp 100
Stage 2. Catch released True. Clamp 100. Plate weights [].  [+10, score 71]
10> assemble wire wood
Rod assembled.  [+0, score 71]
11> ground seal
Stage 3. Catch released True. Clamp 100. Plate weights [].  [+10, score 81]
12> place 150
Stage 3. Catch released True. Clamp 100. Plate weights [150].  [+0, score 81]
13> place 300
Stage 3. Catch released True. Clamp 100. Plate weights [150, 300].  [+10, score 91]
14> take artifact
Stage 4. Catch released True. Clamp 100. Plate weights [150, 300].  [+5, score 96]
15> leave
Outside with artifact.  [+4, score 100]
```

### Variation 1

Use the penknife to open the casing, release the catch, pick the lock, secure the spring, ground the seal, balance the plate, take the artifact and leave. Two distinct ordered fittings and one grounding rod. Weights 100,150,200,250,300g are shared. Inspect knife, seal, spring or scale for clues.

```text
01> read notes
Secure the spring within two actions after picking. Ground before touching the plate. Replace its exact load.  [+0, score 0]
02> inspect spring
Clamp range 200-250g.  [+0, score 0]
03> inspect scale
Plate reads 400g.  [+0, score 0]
04> fit silver
Fitting clicks into place.  [+18, score 18]
05> fit obsidian
Fitting clicks into place.  [+18, score 36]
06> open casing
Stage 1. Catch released False. Clamp None. Plate weights [].  [+10, score 46]
07> release catch
Stage 1. Catch released True. Clamp None. Plate weights [].  [+5, score 51]
08> pick lock
Stage 2. Catch released True. Clamp None. Plate weights [].  [+10, score 61]
09> clamp 200
Stage 2. Catch released True. Clamp 200. Plate weights [].  [+10, score 71]
10> assemble crystal glass
Rod assembled.  [+0, score 71]
11> ground seal
Stage 3. Catch released True. Clamp 200. Plate weights [].  [+10, score 81]
12> place 100
Stage 3. Catch released True. Clamp 200. Plate weights [100].  [+0, score 81]
13> place 300
Stage 3. Catch released True. Clamp 200. Plate weights [100, 300].  [+10, score 91]
14> take artifact
Stage 4. Catch released True. Clamp 200. Plate weights [100, 300].  [+5, score 96]
15> leave
Outside with artifact.  [+4, score 100]
```

## 24 · inheritance-named

### Variation 0

Restore a simulated family history. Six branch links for g-l are missing. Exactly one of documents 1-7 lies. Other sources are reliable. File the heir, their parent, their branch (c or d), the forged document and the branch links for g and i. Change entries freely before submitting the claim. Portraits a-o: Alba, Bruno, Corin, Dara, Esme, Felix, Glen, Hazel, Ivan, Jean, Kit, Lyra, Mara, Noel, Oona.

```text
01> read tapestry
Founders a and b had c and d. Each branch couple has three of g-l. g had m, i had n, k had o. No other descendants.  [+0, score 0]
02> read register
Older branch: d. Births, earliest first: g,h,i,j,k,l,m,n,o.  [+0, score 0]
03> read law
Only descendants inherit. Older lines come first, parent before offspring, older siblings before younger. Dead or nonmagical people pass priority to descendants. Expulsion bars the whole line. Spouses cannot inherit.  [+0, score 0]
04> read status
c and d died. h expelled. g,i,k lack magic. All others alive, magical and in good standing.  [+0, score 0]
05> read aliases
Signatures: g=raven, h=lark, i=wolf, j=hare, k=owl, l=deer  [+0, score 0]
06> heir n
Claim: {'heir': 'n'}  [+20, score 20]
07> parent i
Claim: {'heir': 'n', 'parent': 'i'}  [+10, score 30]
08> branch d
Claim: {'heir': 'n', 'parent': 'i', 'branch': 'd'}  [+10, score 40]
09> forgery 1
Claim: {'heir': 'n', 'parent': 'i', 'branch': 'd', 'forgery': '1'}  [+20, score 60]
10> link g c
Claim: {'heir': 'n', 'parent': 'i', 'branch': 'd', 'forgery': '1', 'link g': 'c'}  [+10, score 70]
11> link i d
Claim: {'heir': 'n', 'parent': 'i', 'branch': 'd', 'forgery': '1', 'link g': 'c', 'link i': 'd'}  [+10, score 80]
12> submit
Vault opens.  [+20, score 100]
```

### Variation 1

Restore a simulated family history. Six branch links for g-l are missing. Exactly one of documents 1-7 lies. Other sources are reliable. File the heir, their parent, their branch (c or d), the forged document and the branch links for g and i. Change entries freely before submitting the claim. Portraits a-o: Alba, Bruno, Corin, Dara, Esme, Felix, Glen, Hazel, Ivan, Jean, Kit, Lyra, Mara, Noel, Oona.

```text
01> read tapestry
Founders a and b had c and d. Each branch couple has three of g-l. g had m, i had n, k had o. No other descendants.  [+0, score 0]
02> read register
Older branch: c. Births, earliest first: g,h,i,j,k,l,m,n,o.  [+0, score 0]
03> read law
Only descendants inherit. Older lines come first, parent before offspring, older siblings before younger. Dead or nonmagical people pass priority to descendants. Expulsion bars the whole line. Spouses cannot inherit.  [+0, score 0]
04> read status
c and d died. h expelled. g,i,k lack magic. All others alive, magical and in good standing.  [+0, score 0]
05> read aliases
Signatures: g=wolf, h=hare, i=raven, j=lark, k=owl, l=deer  [+0, score 0]
06> heir o
Claim: {'heir': 'o'}  [+20, score 20]
07> parent k
Claim: {'heir': 'o', 'parent': 'k'}  [+10, score 30]
08> branch c
Claim: {'heir': 'o', 'parent': 'k', 'branch': 'c'}  [+10, score 40]
09> forgery 6
Claim: {'heir': 'o', 'parent': 'k', 'branch': 'c', 'forgery': '6'}  [+20, score 60]
10> link g d
Claim: {'heir': 'o', 'parent': 'k', 'branch': 'c', 'forgery': '6', 'link g': 'd'}  [+10, score 70]
11> link i d
Claim: {'heir': 'o', 'parent': 'k', 'branch': 'c', 'forgery': '6', 'link g': 'd', 'link i': 'd'}  [+10, score 80]
12> submit
Vault opens.  [+20, score 100]
```

## 25 · inheritance-blind

### Variation 0

Restore a simulated family history. Six branch links for g-l are missing. Exactly one of documents 1-7 lies. Other sources are reliable. File the heir, their parent, their branch (c or d), the forged document and the branch links for g and i. Change entries freely before submitting the claim.

```text
01> read tapestry
Founders a and b had c and d. Each branch couple has three of g-l. g had m, i had n, k had o. No other descendants.  [+0, score 0]
02> read register
Older branch: d. Births, earliest first: g,h,i,j,k,l,m,n,o.  [+0, score 0]
03> read law
Only descendants inherit. Older lines come first, parent before offspring, older siblings before younger. Dead or nonmagical people pass priority to descendants. Expulsion bars the whole line. Spouses cannot inherit.  [+0, score 0]
04> read status
c and d died. h expelled. g,i,k lack magic. All others alive, magical and in good standing.  [+0, score 0]
05> read aliases
Signatures: g=raven, h=lark, i=wolf, j=hare, k=owl, l=deer  [+0, score 0]
06> heir n
Claim: {'heir': 'n'}  [+20, score 20]
07> parent i
Claim: {'heir': 'n', 'parent': 'i'}  [+10, score 30]
08> branch d
Claim: {'heir': 'n', 'parent': 'i', 'branch': 'd'}  [+10, score 40]
09> forgery 1
Claim: {'heir': 'n', 'parent': 'i', 'branch': 'd', 'forgery': '1'}  [+20, score 60]
10> link g c
Claim: {'heir': 'n', 'parent': 'i', 'branch': 'd', 'forgery': '1', 'link g': 'c'}  [+10, score 70]
11> link i d
Claim: {'heir': 'n', 'parent': 'i', 'branch': 'd', 'forgery': '1', 'link g': 'c', 'link i': 'd'}  [+10, score 80]
12> submit
Vault opens.  [+20, score 100]
```

### Variation 1

Restore a simulated family history. Six branch links for g-l are missing. Exactly one of documents 1-7 lies. Other sources are reliable. File the heir, their parent, their branch (c or d), the forged document and the branch links for g and i. Change entries freely before submitting the claim.

```text
01> read tapestry
Founders a and b had c and d. Each branch couple has three of g-l. g had m, i had n, k had o. No other descendants.  [+0, score 0]
02> read register
Older branch: c. Births, earliest first: g,h,i,j,k,l,m,n,o.  [+0, score 0]
03> read law
Only descendants inherit. Older lines come first, parent before offspring, older siblings before younger. Dead or nonmagical people pass priority to descendants. Expulsion bars the whole line. Spouses cannot inherit.  [+0, score 0]
04> read status
c and d died. h expelled. g,i,k lack magic. All others alive, magical and in good standing.  [+0, score 0]
05> read aliases
Signatures: g=wolf, h=hare, i=raven, j=lark, k=owl, l=deer  [+0, score 0]
06> heir o
Claim: {'heir': 'o'}  [+20, score 20]
07> parent k
Claim: {'heir': 'o', 'parent': 'k'}  [+10, score 30]
08> branch c
Claim: {'heir': 'o', 'parent': 'k', 'branch': 'c'}  [+10, score 40]
09> forgery 6
Claim: {'heir': 'o', 'parent': 'k', 'branch': 'c', 'forgery': '6'}  [+20, score 60]
10> link g d
Claim: {'heir': 'o', 'parent': 'k', 'branch': 'c', 'forgery': '6', 'link g': 'd'}  [+10, score 70]
11> link i d
Claim: {'heir': 'o', 'parent': 'k', 'branch': 'c', 'forgery': '6', 'link g': 'd', 'link i': 'd'}  [+10, score 80]
12> submit
Vault opens.  [+20, score 100]
```

## 26 · energy-network

### Variation 0

Redistribute light in eight rooms. a, d, g need 40-50 units each, all others exactly 40. Leave the 50-unit tank empty and pass three more hours of stability. Transfers are in tens. Four hidden shared lines. Persistent overload blows fuses, blackout can cause emergency draws or losses, and a full tank leaks. Two scans. Isolate a line or stabilize a room for three ticks, or repair one fuse, each once. Every command costs a tick. Rooms {'a': 100, 'b': 10, 'c': 10, 'd': 100, 'e': 10, 'f': 10, 'g': 100, 'h': 10}. Tank 0. Broken [].

```text
01> absorb 50 a
a now 50. Tank 50.  [+13, score 13]
02> release 30 b
A ten-unit pulse travels from b to c.  [+6, score 19]
03> release 20 c
c now 40. Tank 0.  [+7, score 26]
04> absorb 50 d
d now 50. Tank 50.  [+13, score 39]
05> release 30 e
A ten-unit pulse travels from e to f.  [+6, score 45]
06> release 20 f
f now 40. Tank 0.  [+7, score 52]
07> absorb 50 g
g now 50. Tank 50.  [+13, score 65]
08> release 30 h
h now 40. Tank 20.  [+9, score 74]
09> release 10 b
b now 40. Tank 10.  [+5, score 79]
10> release 10 e
e now 40. Tank 0.  [+11, score 90]
11> test stability
    Rooms {'a': 50, 'b': 40, 'c': 40, 'd': 50, 'e': 40, 'f': 40, 'g': 50, 'h': 40}. Tank 0. Broken []. All stable for three hours.  [+10, score 100]
```

### Variation 1

Redistribute light in eight rooms. a, b, e need 40-50 units each, all others exactly 40. Leave the 50-unit tank empty and pass three more hours of stability. Transfers are in tens. Four hidden shared lines. Persistent overload blows fuses, blackout can cause emergency draws or losses, and a full tank leaks. Two scans. Isolate a line or stabilize a room for three ticks, or repair one fuse, each once. Every command costs a tick. Rooms {'a': 100, 'b': 100, 'c': 10, 'd': 10, 'e': 100, 'f': 10, 'g': 10, 'h': 10}. Tank 0. Broken [].

```text
01> absorb 50 e
e now 50. Tank 50.  [+13, score 13]
02> release 30 h
A ten-unit pulse travels from h to g.  [+6, score 19]
03> release 20 g
g now 40. Tank 0.  [+7, score 26]
04> absorb 50 a
a now 50. Tank 50.  [+13, score 39]
05> release 30 c
A ten-unit pulse travels from c to d.  [+6, score 45]
06> release 20 d
d now 40. Tank 0.  [+7, score 52]
07> absorb 50 b
b now 50. Tank 50.  [+13, score 65]
08> release 30 f
f now 40. Tank 20.  [+9, score 74]
09> release 10 h
h now 40. Tank 10.  [+5, score 79]
10> release 10 c
c now 40. Tank 0.  [+11, score 90]
11> test stability
    Rooms {'a': 50, 'b': 50, 'c': 40, 'd': 40, 'e': 50, 'f': 40, 'g': 40, 'h': 40}. Tank 0. Broken []. All stable for three hours.  [+10, score 100]
```

## 27 · broom-engineering

### Variation 0

Assemble shaft, bristles, core, ring and steering crystal. Add up to two distinct charms. Complete the course with speed >=102 km/h, turning radius <=4 m, endurance >=32 min, payload >=85 kg and no damage. Tests stress the frame. Replacing the shaft repairs it. You can revise a failed design and retry within the time limit.

```text
01> install maple
Fitted 1 of five. Charms [].  [+10, score 10]
02> install reed
Fitted 2 of five. Charms [].  [+10, score 20]
03> install lunar
Fitted 3 of five. Charms [].  [+10, score 30]
04> install steel
Fitted 4 of five. Charms [].  [+10, score 40]
05> install jade
Fitted 5 of five. Charms [].  [+40, score 80]
06> full course
Course completed.  [+20, score 100]
```

### Variation 1

Assemble shaft, bristles, core, ring and steering crystal. Add up to two distinct charms. Complete the course with speed >=102 km/h, turning radius <=4 m, endurance >=32 min, payload >=85 kg and no damage. Tests stress the frame. Replacing the shaft repairs it. You can revise a failed design and retry within the time limit.

```text
01> install maple
Fitted 1 of five. Charms [].  [+10, score 10]
02> install reed
Fitted 2 of five. Charms [].  [+10, score 20]
03> install storm
Fitted 3 of five. Charms [].  [+10, score 30]
04> install steel
Fitted 4 of five. Charms [].  [+10, score 40]
05> install amber
Fitted 5 of five. Charms [].  [+40, score 80]
06> full course
Course completed.  [+20, score 100]
```

## 28 · optics-named

### Variation 0

Illuminate all three crystals together, avoid X and open the door. Source S at c1 fires east. Grid rows a-e, columns 1-5. # blocks. Only c1 and c2 are outside darkness. Thresholds R20 G15 B25. Inspect the bench and test shots. Grid:
R....
.#.X.
S....
G....
#...B
Sources: a Lumos, b Incendio, c Hand of Glory, d Moonstone, e Phoenix Flame

```text
01> read bench
Place by tool and coordinate. Back mirror turns east south or north west. Slash turns east north or south west. Prism splits white into equal thirds: green straight, red left, blue right. Each cell costs 2, ordinary mirrors 5 extra. Splitters send 45% straight and 45% reflected.  [+0, score 0]
02> read magic
Convert before darkness. The hand loses penetration at ordinary mirrors. Green needs exactly two reflections after splitting. Crossing red and blue trips alarm. Lens boosts once. Filter passes blue and shifts white or gold to blue.  [+0, score 0]
03> source a
Source emits white at power 110. Re-fire after adjustment.  [+10, score 10]
04> converter c2
c2: ('converter', None) Re-fire after adjustment.  [+10, score 20]
05> prism c3
c3: ('prism', None) Re-fire after adjustment.  [+10, score 30]
06> mirror back a3
a3: ('mirror', 'back') Re-fire after adjustment.  [+5, score 35]
07> mirror back c4
c4: ('mirror', 'back') Re-fire after adjustment.  [+5, score 40]
08> mirror slash d4
d4: ('mirror', 'slash') Re-fire after adjustment.  [+5, score 45]
09> magic back e3
e3: ('magic', 'back') Re-fire after adjustment.  [+5, score 50]
10> activate
c2 converter white 108 | c3 prism white 106 | e3 magic blue 31 | e5 blue 27 at B, reflections 1 | c4 mirror green 33 | d4 mirror green 26 | d1 green 15 at G, reflections 2 | a3 mirror red 31 | a1 red 22 at R, reflections 1 Active: ['B', 'G', 'R']. Sensors quiet.  [+46, score 96]
11> open
All three crystals shine. Door opens safely.  [+4, score 100]
```

### Variation 1

Illuminate all three crystals together, avoid X and open the door. Source S at c1 fires east. Grid rows a-e, columns 1-5. # blocks. Only c1 and c2 are outside darkness. Thresholds R20 G15 B25. Inspect the bench and test shots. Grid:
#...B
G....
S....
.#.X.
R....
Sources: c Lumos, d Incendio, a Hand of Glory, e Moonstone, b Phoenix Flame

```text
01> read bench
Place by tool and coordinate. Back mirror turns east south or north west. Slash turns east north or south west. Prism splits white into equal thirds: green straight, red right, blue left. Each cell costs 2, ordinary mirrors 5 extra. Splitters send 45% straight and 45% reflected.  [+0, score 0]
02> read magic
Convert before darkness. The hand loses penetration at ordinary mirrors. Green needs exactly two reflections after splitting. Crossing red and blue trips alarm. Lens boosts once. Filter passes blue and shifts white or gold to blue.  [+0, score 0]
03> source c
Source emits white at power 110. Re-fire after adjustment.  [+10, score 10]
04> converter c2
c2: ('converter', None) Re-fire after adjustment.  [+10, score 20]
05> prism c3
c3: ('prism', None) Re-fire after adjustment.  [+10, score 30]
06> mirror slash e3
e3: ('mirror', 'slash') Re-fire after adjustment.  [+5, score 35]
07> mirror slash c4
c4: ('mirror', 'slash') Re-fire after adjustment.  [+5, score 40]
08> mirror back b4
b4: ('mirror', 'back') Re-fire after adjustment.  [+5, score 45]
09> magic slash a3
a3: ('magic', 'slash') Re-fire after adjustment.  [+5, score 50]
10> activate
c2 converter white 108 | c3 prism white 106 | a3 magic blue 31 | a5 blue 27 at B, reflections 1 | c4 mirror green 33 | b4 mirror green 26 | b1 green 15 at G, reflections 2 | e3 mirror red 31 | e1 red 22 at R, reflections 1 Active: ['B', 'G', 'R']. Sensors quiet.  [+46, score 96]
11> open
All three crystals shine. Door opens safely.  [+4, score 100]
```

## 29 · optics-blind

### Variation 0

Illuminate all three crystals together, avoid X and open the door. Source S at c1 fires east. Grid rows a-e, columns 1-5. # blocks. Only c1 and c2 are outside darkness. Thresholds R20 G15 B25. Inspect the bench and test shots. Grid:
R....
.#.X.
S....
G....
#...B

```text
01> read bench
Place by tool and coordinate. Back mirror turns east south or north west. Slash turns east north or south west. Prism splits white into equal thirds: green straight, red left, blue right. Each cell costs 2, ordinary mirrors 5 extra. Splitters send 45% straight and 45% reflected.  [+0, score 0]
02> read magic
Convert before darkness. The hand loses penetration at ordinary mirrors. Green needs exactly two reflections after splitting. Crossing red and blue trips alarm. Lens boosts once. Filter passes blue and shifts white or gold to blue.  [+0, score 0]
03> source a
Source emits white at power 110. Re-fire after adjustment.  [+10, score 10]
04> converter c2
c2: ('converter', None) Re-fire after adjustment.  [+10, score 20]
05> prism c3
c3: ('prism', None) Re-fire after adjustment.  [+10, score 30]
06> mirror back a3
a3: ('mirror', 'back') Re-fire after adjustment.  [+5, score 35]
07> mirror back c4
c4: ('mirror', 'back') Re-fire after adjustment.  [+5, score 40]
08> mirror slash d4
d4: ('mirror', 'slash') Re-fire after adjustment.  [+5, score 45]
09> magic back e3
e3: ('magic', 'back') Re-fire after adjustment.  [+5, score 50]
10> activate
c2 converter white 108 | c3 prism white 106 | e3 magic blue 31 | e5 blue 27 at B, reflections 1 | c4 mirror green 33 | d4 mirror green 26 | d1 green 15 at G, reflections 2 | a3 mirror red 31 | a1 red 22 at R, reflections 1 Active: ['B', 'G', 'R']. Sensors quiet.  [+46, score 96]
11> open
All three crystals shine. Door opens safely.  [+4, score 100]
```

### Variation 1

Illuminate all three crystals together, avoid X and open the door. Source S at c1 fires east. Grid rows a-e, columns 1-5. # blocks. Only c1 and c2 are outside darkness. Thresholds R20 G15 B25. Inspect the bench and test shots. Grid:
#...B
G....
S....
.#.X.
R....

```text
01> read bench
Place by tool and coordinate. Back mirror turns east south or north west. Slash turns east north or south west. Prism splits white into equal thirds: green straight, red right, blue left. Each cell costs 2, ordinary mirrors 5 extra. Splitters send 45% straight and 45% reflected.  [+0, score 0]
02> read magic
Convert before darkness. The hand loses penetration at ordinary mirrors. Green needs exactly two reflections after splitting. Crossing red and blue trips alarm. Lens boosts once. Filter passes blue and shifts white or gold to blue.  [+0, score 0]
03> source c
Source emits white at power 110. Re-fire after adjustment.  [+10, score 10]
04> converter c2
c2: ('converter', None) Re-fire after adjustment.  [+10, score 20]
05> prism c3
c3: ('prism', None) Re-fire after adjustment.  [+10, score 30]
06> mirror slash e3
e3: ('mirror', 'slash') Re-fire after adjustment.  [+5, score 35]
07> mirror slash c4
c4: ('mirror', 'slash') Re-fire after adjustment.  [+5, score 40]
08> mirror back b4
b4: ('mirror', 'back') Re-fire after adjustment.  [+5, score 45]
09> magic slash a3
a3: ('magic', 'slash') Re-fire after adjustment.  [+5, score 50]
10> activate
c2 converter white 108 | c3 prism white 106 | a3 magic blue 31 | a5 blue 27 at B, reflections 1 | c4 mirror green 33 | b4 mirror green 26 | b1 green 15 at G, reflections 2 | e3 mirror red 31 | e1 red 22 at R, reflections 1 Active: ['B', 'G', 'R']. Sensors quiet.  [+46, score 96]
11> open
All three crystals shine. Door opens safely.  [+4, score 100]
```

## 30 · ancient-device

### Variation 0

Discover the black box. Produce three signatures in order without resetting. Targets (inclusive light range, maximum temperature, exact frequency): ((38, 43, 75, 120), (51, 56, 85, 180), (21, 26, 50, 90)). Set all four controls before first activation. Settings persist. Heat, residue and charge persist. Wrong outputs do not advance the stage.

```text
01> energy 5
Controls: ['5', 'unset', 'unset', 'unset']  [+4, score 4]
02> crystal white
Controls: ['5', 'white', 'unset', 'unset']  [+4, score 8]
03> rotate ccw
Controls: ['5', 'white', 'ccw', 'unset']  [+4, score 12]
04> rune star
Controls: ['5', 'white', 'ccw', 'star']  [+4, score 16]
05> activate
Light 38, temperature 68, frequency 120. Signatures 1/3.  [+19, score 35]
06> cool
Controls: ['5', 'white', 'ccw', 'star']  [+4, score 39]
07> crystal red
Controls: ['5', 'red', 'ccw', 'star']  [+4, score 43]
08> activate
Light 53, temperature 68, frequency 180. Signatures 2/3.  [+24, score 67]
09> cool
Controls: ['5', 'red', 'ccw', 'star']  [+4, score 71]
10> energy 1
Controls: ['1', 'red', 'ccw', 'star']  [+4, score 75]
11> crystal green
Controls: ['1', 'green', 'ccw', 'star']  [+4, score 79]
12> activate
Light 21, temperature 28, frequency 90. Signatures 3/3. Chamber opens.  [+21, score 100]
```

### Variation 1

Discover the black box. Produce three signatures in order without resetting. Targets (inclusive light range, maximum temperature, exact frequency): ((38, 43, 75, 120), (51, 56, 85, 180), (21, 26, 50, 90)). Set all four controls before first activation. Settings persist. Heat, residue and charge persist. Wrong outputs do not advance the stage.

```text
01> energy 5
Controls: ['5', 'unset', 'unset', 'unset']  [+4, score 4]
02> crystal green
Controls: ['5', 'green', 'unset', 'unset']  [+4, score 8]
03> rotate cw
Controls: ['5', 'green', 'cw', 'unset']  [+4, score 12]
04> rune moon
Controls: ['5', 'green', 'cw', 'moon']  [+4, score 16]
05> activate
Light 38, temperature 68, frequency 120. Signatures 1/3.  [+19, score 35]
06> cool
Controls: ['5', 'green', 'cw', 'moon']  [+4, score 39]
07> crystal white
Controls: ['5', 'white', 'cw', 'moon']  [+4, score 43]
08> activate
Light 53, temperature 68, frequency 180. Signatures 2/3.  [+24, score 67]
09> cool
Controls: ['5', 'white', 'cw', 'moon']  [+4, score 71]
10> energy 1
Controls: ['1', 'white', 'cw', 'moon']  [+4, score 75]
11> crystal blue
Controls: ['1', 'blue', 'cw', 'moon']  [+4, score 79]
12> activate
Light 21, temperature 28, frequency 90. Signatures 3/3. Chamber opens.  [+21, score 100]
```
