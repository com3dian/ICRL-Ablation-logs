# Hard 30 reviewer traces, tasks 11–30

Keep these reference solutions outside model prompts. Some actions rely on earlier exploration, including prior observations on the evidence tasks. For tasks 1–10 see [Hard 10](../hogwartsworld_hard10/TRACES.md).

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

Move five Mandrakes to empty pots on a 2 by 4 grid (1-4 above 5-8). Only orthogonal neighbors interact. Make all five sing for the first time on the same night without injury, distress or escape. Declare together. Limited single-night spells: four sleeps, one calm and one fertilizer. Only dusk advances time. Starting pots: {'a': 4, 'b': 3, 'c': 6, 'd': 8, 'e': 2}

```text
01> move e 5
{'a': 4, 'b': 3, 'c': 6, 'd': 8, 'e': 5}  [+2, score 2]
02> move c 2
{'a': 4, 'b': 3, 'c': 2, 'd': 8, 'e': 5}  [+19, score 21]
03> move a 1
{'a': 1, 'b': 3, 'c': 2, 'd': 8, 'e': 5}  [+2, score 23]
04> move b 7
{'a': 1, 'b': 7, 'c': 2, 'd': 8, 'e': 5}  [+2, score 25]
05> sleep a
Next night [('sleep', 'a')]. Left {'sleep': 3, 'calm': 1, 'feed': 1}.  [+3, score 28]
06> sleep b
Next night [('sleep', 'a'), ('sleep', 'b')]. Left {'sleep': 2, 'calm': 1, 'feed': 1}.  [+3, score 31]
07> sleep d
Next night [('sleep', 'a'), ('sleep', 'b'), ('sleep', 'd')]. Left {'sleep': 1, 'calm': 1, 'feed': 1}.  [+3, score 34]
08> dusk
Pots {'a': 1, 'b': 7, 'c': 2, 'd': 8, 'e': 5}. Growth nights left {'a': 3, 'b': 2, 'c': 3, 'd': 3, 'e': 3}. Stressed [], injured [], escaped [].  [+4, score 38]
09> sleep b
Next night [('sleep', 'b')]. Left {'sleep': 0, 'calm': 1, 'feed': 1}.  [+3, score 41]
10> dusk
Pots {'a': 1, 'b': 7, 'c': 2, 'd': 8, 'e': 5}. Growth nights left {'a': 2, 'b': 2, 'c': 2, 'd': 2, 'e': 2}. Stressed [], injured [], escaped [].  [+8, score 49]
11> dusk
Pots {'a': 1, 'b': 7, 'c': 2, 'd': 8, 'e': 5}. Growth nights left {'a': 1, 'b': 1, 'c': 1, 'd': 1, 'e': 1}. Stressed [], injured [], escaped [].  [+10, score 59]
12> dusk
Pots {'a': 1, 'b': 7, 'c': 2, 'd': 8, 'e': 5}. Growth nights left {'a': 0, 'b': 0, 'c': 0, 'd': 0, 'e': 0}. Stressed [], injured [], escaped [].  [+30, score 89]
13> declare
Pots {'a': 1, 'b': 7, 'c': 2, 'd': 8, 'e': 5}. Growth nights left {'a': 0, 'b': 0, 'c': 0, 'd': 0, 'e': 0}. Stressed [], injured [], escaped []. All five sing.  [+11, score 100]
```

### Variation 1

Move five Mandrakes to empty pots on a 2 by 4 grid (1-4 above 5-8). Only orthogonal neighbors interact. Make all five sing for the first time on the same night without injury, distress or escape. Declare together. Limited single-night spells: four sleeps, one calm and one fertilizer. Only dusk advances time. Starting pots: {'a': 1, 'b': 2, 'c': 7, 'd': 5, 'e': 3}

```text
01> move e 8
{'a': 1, 'b': 2, 'c': 7, 'd': 5, 'e': 8}  [+2, score 2]
02> move c 3
{'a': 1, 'b': 2, 'c': 3, 'd': 5, 'e': 8}  [+19, score 21]
03> move a 4
{'a': 4, 'b': 2, 'c': 3, 'd': 5, 'e': 8}  [+2, score 23]
04> move b 6
{'a': 4, 'b': 6, 'c': 3, 'd': 5, 'e': 8}  [+2, score 25]
05> sleep a
Next night [('sleep', 'a')]. Left {'sleep': 3, 'calm': 1, 'feed': 1}.  [+3, score 28]
06> sleep b
Next night [('sleep', 'a'), ('sleep', 'b')]. Left {'sleep': 2, 'calm': 1, 'feed': 1}.  [+3, score 31]
07> sleep e
Next night [('sleep', 'a'), ('sleep', 'b'), ('sleep', 'e')]. Left {'sleep': 1, 'calm': 1, 'feed': 1}.  [+3, score 34]
08> dusk
Pots {'a': 4, 'b': 6, 'c': 3, 'd': 5, 'e': 8}. Growth nights left {'a': 2, 'b': 3, 'c': 3, 'd': 3, 'e': 3}. Stressed [], injured [], escaped [].  [+4, score 38]
09> sleep a
Next night [('sleep', 'a')]. Left {'sleep': 0, 'calm': 1, 'feed': 1}.  [+3, score 41]
10> dusk
Pots {'a': 4, 'b': 6, 'c': 3, 'd': 5, 'e': 8}. Growth nights left {'a': 2, 'b': 2, 'c': 2, 'd': 2, 'e': 2}. Stressed [], injured [], escaped [].  [+8, score 49]
11> dusk
Pots {'a': 4, 'b': 6, 'c': 3, 'd': 5, 'e': 8}. Growth nights left {'a': 1, 'b': 1, 'c': 1, 'd': 1, 'e': 1}. Stressed [], injured [], escaped [].  [+10, score 59]
12> dusk
Pots {'a': 4, 'b': 6, 'c': 3, 'd': 5, 'e': 8}. Growth nights left {'a': 0, 'b': 0, 'c': 0, 'd': 0, 'e': 0}. Stressed [], injured [], escaped [].  [+30, score 89]
13> declare
Pots {'a': 4, 'b': 6, 'c': 3, 'd': 5, 'e': 8}. Growth nights left {'a': 0, 'b': 0, 'c': 0, 'd': 0, 'e': 0}. Stressed [], injured [], escaped []. All five sing.  [+11, score 100]
```

## 13 · unicorn-ages

### Variation 0

Order eight unicorns youngest first. Ages 1 through 8 each occur once. Reconcile developmental anomalies with the diary and rescue records. Each physical reading gives a band, not an exact birth date. Rank 8 distinct labels in order and submit once.

```text
01> read guide
Age bands 0-1 gold, 2-3 silver, 4-5 short horn, 6-7 silver-white, 8+ white. Growth adds two to coat and horn age. Freeze subtracts one from all development. Teeth index = floor((development + diet bonus 2)/3). Aura index = floor((development - illness penalty 2)/3). Rings = max(0, coat age minus 3), reset to zero by regrowth.  [+0, score 0]
02> read diary
g is three years older than f. c is younger than b. e and d are one year apart.  [+0, score 0]
03> read rescues
h is two years older than g. a is older than b but younger than e.  [+0, score 0]
04> rank f
Filed: f  [+0, score 0]
05> rank c
Filed: f, c  [+0, score 0]
06> rank b
Filed: f, c, b  [+0, score 0]
07> rank g
Filed: f, c, b, g  [+0, score 0]
08> rank a
Filed: f, c, b, g, a  [+0, score 0]
09> rank h
Filed: f, c, b, g, a, h  [+0, score 0]
10> rank e
Filed: f, c, b, g, a, h, e  [+0, score 0]
11> rank d
Filed: f, c, b, g, a, h, e, d  [+0, score 0]
12> submit
Chronology seals illuminate in sequence.  [+100, score 100]
```

### Variation 1

Order eight unicorns youngest first. Ages 1 through 8 each occur once. Reconcile developmental anomalies with the diary and rescue records. Each physical reading gives a band, not an exact birth date. Rank 8 distinct labels in order and submit once.

```text
01> read guide
Age bands 0-1 gold, 2-3 silver, 4-5 short horn, 6-7 silver-white, 8+ white. Growth adds two to coat and horn age. Freeze subtracts one from all development. Teeth index = floor((development + diet bonus 2)/3). Aura index = floor((development - illness penalty 2)/3). Rings = max(0, coat age minus 3), reset to zero by regrowth.  [+0, score 0]
02> read diary
a is three years older than h. d is younger than e. g and f are one year apart.  [+0, score 0]
03> read rescues
b is two years older than a. c is older than e but younger than g.  [+0, score 0]
04> rank h
Filed: h  [+0, score 0]
05> rank d
Filed: h, d  [+0, score 0]
06> rank e
Filed: h, d, e  [+0, score 0]
07> rank a
Filed: h, d, e, a  [+0, score 0]
08> rank c
Filed: h, d, e, a, c  [+0, score 0]
09> rank b
Filed: h, d, e, a, c, b  [+0, score 0]
10> rank g
Filed: h, d, e, a, c, b, g  [+0, score 0]
11> rank f
Filed: h, d, e, a, c, b, g, f  [+0, score 0]
12> submit
Chronology seals illuminate in sequence.  [+100, score 100]
```

## 14 · greenhouse-incident

### Variation 0

Find two independent faults behind a greenhouse explosion. Mark two root devices and repair them. Run the simulation and submit only after all eight operate safely for 24h. Restart restores the original faults. Patches to downstream symptoms can hide the blast.

```text
01> read logs
Heat spike, plant surge, gas, rupture. Some sensor clocks lag. Compare interventions.  [+0, score 0]
02> inspect traces
2h alarms ['amplifier', 'controller', 'cooler', 'heater', 'lamp'] | 6h alarms ['amplifier', 'controller', 'cooler', 'heater', 'lamp', 'vent'] | 12h alarms ['amplifier', 'barrier', 'controller', 'cooler', 'heater', 'lamp', 'vent'] | 24h alarms ['amplifier', 'barrier', 'controller', 'cooler', 'heater', 'lamp', 'vent']  [+0, score 0]
03> repair vent
repair vent. Run again.  [+0, score 0]
04> simulate
At 6h abnormal ['amplifier', 'controller', 'cooler', 'heater', 'lamp']. At 24h abnormal ['amplifier', 'barrier', 'controller', 'cooler', 'heater', 'lamp'], offline []. Explosion.  [+0, score 0]
05> restart
Original incident restored.  [+0, score 0]
06> repair controller
repair controller. Run again.  [+0, score 0]
07> simulate
At 6h abnormal ['cooler', 'heater']. At 24h abnormal ['barrier', 'cooler', 'heater'], offline []. Explosion.  [+0, score 0]
08> repair cooler
repair cooler. Run again.  [+0, score 0]
09> simulate
At 6h abnormal []. At 24h abnormal [], offline []. Greenhouse intact.  [+40, score 40]
10> mark controller
Marked: ['controller']  [+0, score 40]
11> mark cooler
Marked: ['controller', 'cooler']  [+0, score 40]
12> submit
All systems stable. Incident reconstructed.  [+60, score 100]
```

### Variation 1

Find two independent faults behind a greenhouse explosion. Mark two root devices and repair them. Run the simulation and submit only after all eight operate safely for 24h. Restart restores the original faults. Patches to downstream symptoms can hide the blast.

```text
01> read logs
Heat spike, plant surge, gas, rupture. Some sensor clocks lag. Compare interventions.  [+0, score 0]
02> inspect traces
2h alarms ['amplifier', 'cooler', 'heater', 'lamp', 'pump'] | 6h alarms ['amplifier', 'cooler', 'heater', 'lamp', 'pump', 'vent'] | 12h alarms ['amplifier', 'barrier', 'cooler', 'heater', 'lamp', 'pump', 'vent'] | 24h alarms ['amplifier', 'barrier', 'cooler', 'heater', 'lamp', 'pump', 'vent']  [+0, score 0]
03> repair vent
repair vent. Run again.  [+0, score 0]
04> simulate
At 6h abnormal ['amplifier', 'cooler', 'heater', 'lamp', 'pump']. At 24h abnormal ['amplifier', 'barrier', 'cooler', 'heater', 'lamp', 'pump'], offline []. Explosion.  [+0, score 0]
05> restart
Original incident restored.  [+0, score 0]
06> repair amplifier
repair amplifier. Run again.  [+0, score 0]
07> simulate
At 6h abnormal ['cooler', 'heater', 'pump']. At 24h abnormal ['barrier', 'cooler', 'heater', 'pump'], offline []. Explosion.  [+0, score 0]
08> repair pump
repair pump. Run again.  [+0, score 0]
09> simulate
At 6h abnormal []. At 24h abnormal [], offline []. Greenhouse intact.  [+40, score 40]
10> mark amplifier
Marked: ['amplifier']  [+0, score 40]
11> mark pump
Marked: ['amplifier', 'pump']  [+0, score 40]
12> submit
All systems stable. Incident reconstructed.  [+60, score 100]
```

## 15 · moving-staircases

### Variation 0

From hall a visit eight-room Hogwarts, collect red at b, blue at d, green at f and place all three in tower h. Each command advances every rotating landing. Three stairs per room. Two- and three-beat cycles. Listen for clock cues. One local freeze, one local reversal, two reveals. Room a. Clock strikes 1. Seals []

```text
01> take left
Room b. Clock strikes 2. Seals []  [+4, score 4]
02> collect
Red reverses c-e. Room b. Clock strikes 1. Seals ['red']  [+19, score 23]
03> take left
Room c. Clock strikes 1. Seals ['red']  [+4, score 27]
04> take left
Room d. Clock strikes 1. Seals ['red']  [+4, score 31]
05> collect
Blue holds c,e,g for two ticks. Room d. Clock strikes 2. Seals ['red', 'blue']  [+19, score 50]
06> take left
Room e. Clock strikes 2. Seals ['red', 'blue']  [+4, score 54]
07> take right
Room f. Clock strikes 2. Seals ['red', 'blue']  [+4, score 58]
08> collect
Green opens the tower link. Room f. Clock strikes 1. Seals ['red', 'blue', 'green']  [+19, score 77]
09> take right
Room g. Clock strikes 2. Seals ['red', 'blue', 'green']  [+4, score 81]
10> take left
Room h. Clock strikes 1. Seals ['red', 'blue', 'green']  [+4, score 85]
11> place seals
Three sockets light up. Tower opens.  [+15, score 100]
```

### Variation 1

From hall a visit eight-room Hogwarts, collect red at b, blue at d, green at f and place all three in tower h. Each command advances every rotating landing. Three stairs per room. Two- and three-beat cycles. Listen for clock cues. One local freeze, one local reversal, two reveals. Room a. Clock strikes 1. Seals []

```text
01> take right
Room b. Clock strikes 2. Seals []  [+4, score 4]
02> collect
Red reverses c-e. Room b. Clock strikes 1. Seals ['red']  [+19, score 23]
03> take middle
Room c. Clock strikes 1. Seals ['red']  [+4, score 27]
04> take left
Room d. Clock strikes 1. Seals ['red']  [+4, score 31]
05> collect
Blue holds c,e,g for two ticks. Room d. Clock strikes 2. Seals ['red', 'blue']  [+19, score 50]
06> take right
Room e. Clock strikes 2. Seals ['red', 'blue']  [+4, score 54]
07> take left
Room f. Clock strikes 2. Seals ['red', 'blue']  [+4, score 58]
08> collect
Green opens the tower link. Room f. Clock strikes 1. Seals ['red', 'blue', 'green']  [+19, score 77]
09> take right
Room g. Clock strikes 2. Seals ['red', 'blue', 'green']  [+4, score 81]
10> take right
Room h. Clock strikes 1. Seals ['red', 'blue', 'green']  [+4, score 85]
11> place seals
Three sockets light up. Tower opens.  [+15, score 100]
```

## 16 · wand-matching-named

### Variation 0

Assign one wand a-f per pupil 1-6, test each for stable casting and form a group shield. Warm grip and initial sparks can mislead. Sparks partially bind a wand. Release any bond to reassign it. Check adjacent pairs before casting the group shield. Pupils: Rowan, Hazel, Felix, Iris, Bram, Nora. Wands: a holly with phoenix, b ash with unicorn, c yew with phoenix, d willow with unicorn, e maple with dragon, f oak with dragon

```text
01> read resonance
Pupils stand in a line. Adjacent phoenix cores or two adjacent attack wands collide.  [+0, score 0]
02> give c to 1
Warm grip.  [+9, score 9]
03> test 1
Sparks settle into a steady beam. Bond sealed.  [+5, score 14]
04> give d to 2
Warm grip.  [+9, score 23]
05> test 2
Sparks settle into a steady beam. Bond sealed.  [+5, score 28]
06> give b to 3
Warm grip.  [+9, score 37]
07> test 3
Sparks settle into a steady beam. Bond sealed.  [+5, score 42]
08> give f to 4
Warm grip.  [+9, score 51]
09> test 4
Sparks settle into a steady beam. Bond sealed.  [+5, score 56]
10> give e to 5
Warm grip.  [+9, score 65]
11> test 5
Sparks settle into a steady beam. Bond sealed.  [+5, score 70]
12> give a to 6
Warm grip.  [+9, score 79]
13> test 6
Sparks settle into a steady beam. Bond sealed.  [+5, score 84]
14> group spell
A single steady shield forms.  [+16, score 100]
```

### Variation 1

Assign one wand a-f per pupil 1-6, test each for stable casting and form a group shield. Warm grip and initial sparks can mislead. Sparks partially bind a wand. Release any bond to reassign it. Check adjacent pairs before casting the group shield. Pupils: Rowan, Hazel, Felix, Iris, Bram, Nora. Wands: c holly with phoenix, f ash with unicorn, d yew with phoenix, a willow with unicorn, e maple with dragon, b oak with dragon

```text
01> read resonance
Pupils stand in a line. Adjacent phoenix cores or two adjacent attack wands collide.  [+0, score 0]
02> give d to 1
Warm grip.  [+9, score 9]
03> test 1
Sparks settle into a steady beam. Bond sealed.  [+5, score 14]
04> give a to 2
Warm grip.  [+9, score 23]
05> test 2
Sparks settle into a steady beam. Bond sealed.  [+5, score 28]
06> give f to 3
Warm grip.  [+9, score 37]
07> test 3
Sparks settle into a steady beam. Bond sealed.  [+5, score 42]
08> give b to 4
Warm grip.  [+9, score 51]
09> test 4
Sparks settle into a steady beam. Bond sealed.  [+5, score 56]
10> give e to 5
Warm grip.  [+9, score 65]
11> test 5
Sparks settle into a steady beam. Bond sealed.  [+5, score 70]
12> give c to 6
Warm grip.  [+9, score 79]
13> test 6
Sparks settle into a steady beam. Bond sealed.  [+5, score 84]
14> group spell
A single steady shield forms.  [+16, score 100]
```

## 17 · wand-matching-blind

### Variation 0

Assign one wand a-f per pupil 1-6, test each for stable casting and form a group shield. Warm grip and initial sparks can mislead. Sparks partially bind a wand. Release any bond to reassign it. Check adjacent pairs before casting the group shield.

```text
01> read resonance
Pupils stand in a line. Adjacent phoenix cores or two adjacent attack wands collide.  [+0, score 0]
02> give c to 1
Warm grip.  [+9, score 9]
03> test 1
Sparks settle into a steady beam. Bond sealed.  [+5, score 14]
04> give d to 2
Warm grip.  [+9, score 23]
05> test 2
Sparks settle into a steady beam. Bond sealed.  [+5, score 28]
06> give b to 3
Warm grip.  [+9, score 37]
07> test 3
Sparks settle into a steady beam. Bond sealed.  [+5, score 42]
08> give f to 4
Warm grip.  [+9, score 51]
09> test 4
Sparks settle into a steady beam. Bond sealed.  [+5, score 56]
10> give e to 5
Warm grip.  [+9, score 65]
11> test 5
Sparks settle into a steady beam. Bond sealed.  [+5, score 70]
12> give a to 6
Warm grip.  [+9, score 79]
13> test 6
Sparks settle into a steady beam. Bond sealed.  [+5, score 84]
14> group spell
A single steady shield forms.  [+16, score 100]
```

### Variation 1

Assign one wand a-f per pupil 1-6, test each for stable casting and form a group shield. Warm grip and initial sparks can mislead. Sparks partially bind a wand. Release any bond to reassign it. Check adjacent pairs before casting the group shield.

```text
01> read resonance
Pupils stand in a line. Adjacent phoenix cores or two adjacent attack wands collide.  [+0, score 0]
02> give d to 1
Warm grip.  [+9, score 9]
03> test 1
Sparks settle into a steady beam. Bond sealed.  [+5, score 14]
04> give a to 2
Warm grip.  [+9, score 23]
05> test 2
Sparks settle into a steady beam. Bond sealed.  [+5, score 28]
06> give f to 3
Warm grip.  [+9, score 37]
07> test 3
Sparks settle into a steady beam. Bond sealed.  [+5, score 42]
08> give b to 4
Warm grip.  [+9, score 51]
09> test 4
Sparks settle into a steady beam. Bond sealed.  [+5, score 56]
10> give e to 5
Warm grip.  [+9, score 65]
11> test 5
Sparks settle into a steady beam. Bond sealed.  [+5, score 70]
12> give c to 6
Warm grip.  [+9, score 79]
13> test 6
Sparks settle into a steady beam. Bond sealed.  [+5, score 84]
14> group spell
A single steady shield forms.  [+16, score 100]
```

## 18 · biological-lifespans

### Variation 0

Identify the three longest final biological lifespans, longest first. Wake dates are uncertain. Prove the same ordering for every possible date. Years in event files are relative to birth. Rank 3 distinct labels in order and submit once.

```text
01> read manual
Intervals exclude right endpoint. At the start of the rejuvenation year subtract the listed loss once, floor zero. Normal rate 1, fast x2, slow x0.5. Suspension overrides both. Loop doubles each year's net aging, never the loss. Witness bounds inclusive.  [+0, score 0]
02> registry f
Born 1725, died 1854.  [+0, score 0]
03> medical f
Asleep from 20, wake page torn. Fast 12-54. Slow 30-50.  [+0, score 0]
04> temporal f
Loss 7 at year 62. Loop 70-80.  [+0, score 0]
05> witness f
Wake bounds [36, 39]  [+0, score 0]
06> registry a
Born 1743, died 1841.  [+0, score 0]
07> medical a
Asleep from 15, wake page torn. Fast 25-55. Slow 31-43.  [+0, score 0]
08> temporal a
Loss 6 at year 50. Loop 40-52.  [+0, score 0]
09> witness a
Wake bounds [26, 29]  [+0, score 0]
10> rank f
Filed: f  [+0, score 0]
11> rank a
Filed: f, a  [+0, score 0]
12> rank c
Filed: f, a, c  [+0, score 0]
13> submit
The three intervals outrank all other records in that order.  [+100, score 100]
```

### Variation 1

Identify the three longest final biological lifespans, longest first. Wake dates are uncertain. Prove the same ordering for every possible date. Years in event files are relative to birth. Rank 3 distinct labels in order and submit once.

```text
01> read manual
Intervals exclude right endpoint. At the start of the rejuvenation year subtract the listed loss once, floor zero. Normal rate 1, fast x2, slow x0.5. Suspension overrides both. Loop doubles each year's net aging, never the loss. Witness bounds inclusive.  [+0, score 0]
02> registry b
Born 1750, died 1879.  [+0, score 0]
03> medical b
Asleep from 20, wake page torn. Fast 12-54. Slow 30-50.  [+0, score 0]
04> temporal b
Loss 7 at year 62. Loop 70-80.  [+0, score 0]
05> witness b
Wake bounds [36, 39]  [+0, score 0]
06> registry d
Born 1711, died 1813.  [+0, score 0]
07> medical d
Asleep from 15, wake page torn. Fast 25-55. Slow 31-43.  [+0, score 0]
08> temporal d
Loss 6 at year 50. Loop 40-52.  [+0, score 0]
09> witness d
Wake bounds [26, 29]  [+0, score 0]
10> rank b
Filed: b  [+0, score 0]
11> rank d
Filed: b, d  [+0, score 0]
12> rank h
Filed: b, d, h  [+0, score 0]
13> submit
The three intervals outrank all other records in that order.  [+100, score 100]
```

## 19 · phoenix-cycles

### Variation 0

Complete three phoenix lives totalling at least 300 years with three rebirths. Select a food, home and charm anew before each advance. Ash vitality carries to the next life. Examine ashes or feathers to investigate delayed effects.

```text
01> feed seeds
Current selections {'feed': 2}  [+5, score 5]
02> home forest
Current selections {'feed': 2, 'home': 1}  [+7, score 12]
03> cast rebirth
Current selections {'feed': 2, 'home': 1, 'cast': 2}  [+9, score 21]
04> advance
Phoenix reborn after 53 years. Lives [53]. Ashes and feathers: radiant  [+8, score 29]
05> inspect ashes
Ashes and feathers: radiant  [+0, score 29]
06> feed nectar
Current selections {'feed': 1}  [+7, score 36]
07> home forest
Current selections {'feed': 1, 'home': 1}  [+9, score 45]
08> cast rebirth
Current selections {'feed': 1, 'home': 1, 'cast': 2}  [+10, score 55]
09> advance
Phoenix reborn after 117 years. Lives [53, 117]. Ashes and feathers: radiant  [+9, score 64]
10> inspect ashes
Ashes and feathers: radiant  [+0, score 64]
11> feed berries
Current selections {'feed': 0}  [+6, score 70]
12> home volcano
Current selections {'feed': 0, 'home': 0}  [+8, score 78]
13> cast vitality
Current selections {'feed': 0, 'home': 0, 'cast': 0}  [+11, score 89]
14> advance
Phoenix reborn after 183 years. Lives [53, 117, 183]. Ashes and feathers: pale and cracked Total 353 years.  [+11, score 100]
```

### Variation 1

Complete three phoenix lives totalling at least 300 years with three rebirths. Select a food, home and charm anew before each advance. Ash vitality carries to the next life. Examine ashes or feathers to investigate delayed effects.

```text
01> feed nectar
Current selections {'feed': 1}  [+5, score 5]
02> home peak
Current selections {'feed': 1, 'home': 2}  [+7, score 12]
03> cast rebirth
Current selections {'feed': 1, 'home': 2, 'cast': 2}  [+9, score 21]
04> advance
Phoenix reborn after 53 years. Lives [53]. Ashes and feathers: radiant  [+8, score 29]
05> inspect ashes
Ashes and feathers: radiant  [+0, score 29]
06> feed berries
Current selections {'feed': 0}  [+7, score 36]
07> home peak
Current selections {'feed': 0, 'home': 2}  [+9, score 45]
08> cast rebirth
Current selections {'feed': 0, 'home': 2, 'cast': 2}  [+10, score 55]
09> advance
Phoenix reborn after 117 years. Lives [53, 117]. Ashes and feathers: radiant  [+9, score 64]
10> inspect ashes
Ashes and feathers: radiant  [+0, score 64]
11> feed seeds
Current selections {'feed': 2}  [+6, score 70]
12> home forest
Current selections {'feed': 2, 'home': 1}  [+8, score 78]
13> cast vitality
Current selections {'feed': 2, 'home': 1, 'cast': 0}  [+11, score 89]
14> advance
Phoenix reborn after 183 years. Lives [53, 117, 183]. Ashes and feathers: pale and cracked Total 353 years.  [+11, score 100]
```

## 20 · lifespan-sampling

### Variation 0

Rank the three shortest species by the mean natural lifespan of three fixed simulated individuals, shortest first. Each chamber runs four specimens per attempt. One displays half time. Calibrate with the 20-year crystal. Scans are bounds on true means. The mirror only distinguishes gaps above five years. Rank 3 distinct labels in order and submit once.

```text
01> calibrate x
Reference expires at 20 displayed years.  [+0, score 0]
02> calibrate y
Reference expires at 10.0 displayed years.  [+0, score 0]
03> measure d1 in x
Display 13 years. Runs left 3.  [+0, score 0]
04> measure d2 in x
Display 14 years. Runs left 2.  [+0, score 0]
05> measure d3 in x
Display 12 years. Runs left 1.  [+0, score 0]
06> measure a1 in y
Display 6.0 years. Runs left 3.  [+0, score 0]
07> measure a2 in y
Display 9.0 years. Runs left 2.  [+0, score 0]
08> measure a3 in y
Display 7.5 years. Runs left 1.  [+0, score 0]
09> rank d
Filed: d  [+0, score 0]
10> rank a
Filed: d, a  [+0, score 0]
11> rank f
Filed: d, a, f  [+0, score 0]
12> submit
The three means agree with the ranked archive.  [+100, score 100]
```

### Variation 1

Rank the three shortest species by the mean natural lifespan of three fixed simulated individuals, shortest first. Each chamber runs four specimens per attempt. One displays half time. Calibrate with the 20-year crystal. Scans are bounds on true means. The mirror only distinguishes gaps above five years. Rank 3 distinct labels in order and submit once.

```text
01> calibrate x
Reference expires at 10.0 displayed years.  [+0, score 0]
02> calibrate y
Reference expires at 20 displayed years.  [+0, score 0]
03> measure a1 in x
Display 6.5 years. Runs left 3.  [+0, score 0]
04> measure a2 in x
Display 7.0 years. Runs left 2.  [+0, score 0]
05> measure a3 in x
Display 6.0 years. Runs left 1.  [+0, score 0]
06> measure e1 in y
Display 12 years. Runs left 3.  [+0, score 0]
07> measure e2 in y
Display 18 years. Runs left 2.  [+0, score 0]
08> measure e3 in y
Display 15 years. Runs left 1.  [+0, score 0]
09> rank a
Filed: a  [+0, score 0]
10> rank e
Filed: a, e  [+0, score 0]
11> rank d
Filed: a, e, d  [+0, score 0]
12> submit
The three means agree with the ranked archive.  [+100, score 100]
```

## 21 · potion-mission-named

### Variation 0

Retrieve the submerged relic and reach shore. Each command costs one tick. Enter tunnel breathing, pass unseen, cross protected, lift the gate, take the relic, dash back before the current catches you, then reach shore. Six single-use vials. The return current needs speed. Check the inscription for the relic's side effect. Vials: a gills, b invisibility, c strength, d ward, e speed, f restoration

```text
01> drink b
invisibility starts at tick 3. Tick 1. Active []. Next: enter tunnel  [+7, score 7]
02> drink a
gills starts at tick 3. Tick 2. Active []. Next: enter tunnel  [+8, score 15]
03> enter tunnel
enter tunnel completed. Tick 3. Active ['gills', 'invisibility']. Next: pass guardian  [+9, score 24]
04> pass guardian
pass guardian completed. Tick 4. Active ['gills', 'invisibility']. Next: cross curse  [+6, score 30]
05> drink d
ward starts at tick 6. Tick 5. Active ['gills']. Next: cross curse  [+6, score 36]
06> cross curse
cross curse completed. Tick 6. Active ['gills', 'ward']. Next: lift gate  [+6, score 42]
07> drink f
restoration starts now. Tick 7. Active ['gills', 'ward']. Next: lift gate  [+3, score 45]
08> drink c
strength starts now. Tick 8. Active ['gills', 'strength']. Next: lift gate  [+7, score 52]
09> lift gate
lift gate completed. Tick 9. Active ['gills', 'strength']. Next: take relic  [+6, score 58]
10> take relic
Relic vibration weakens gills. take relic completed. Tick 10. Active ['gills', 'strength']. Next: dash back  [+13, score 71]
11> drink e
speed starts now. Tick 11. Active ['gills', 'speed']. Next: dash back  [+7, score 78]
12> dash back
dash back completed. Tick 12. Active ['gills', 'speed']. Next: reach shore  [+14, score 92]
13> reach shore
On shore breathing normally with the intact relic.  [+8, score 100]
```

### Variation 1

Retrieve the submerged relic and reach shore. Each command costs one tick. Enter tunnel breathing, pass unseen, cross protected, lift the gate, take the relic, dash back before the current catches you, then reach shore. Six single-use vials. The return current needs speed. Check the inscription for the relic's side effect. Vials: c gills, f invisibility, a strength, d ward, b speed, e restoration

```text
01> drink f
invisibility starts at tick 3. Tick 1. Active []. Next: enter tunnel  [+7, score 7]
02> drink c
gills starts at tick 3. Tick 2. Active []. Next: enter tunnel  [+7, score 14]
03> enter tunnel
enter tunnel completed. Tick 3. Active ['gills', 'invisibility']. Next: pass guardian  [+10, score 24]
04> pass guardian
pass guardian completed. Tick 4. Active ['gills', 'invisibility']. Next: cross curse  [+5, score 29]
05> drink d
ward starts at tick 6. Tick 5. Active ['gills']. Next: cross curse  [+6, score 35]
06> cross curse
cross curse completed. Tick 6. Active ['gills', 'ward']. Next: lift gate  [+6, score 41]
07> drink e
restoration starts now. Tick 7. Active ['gills', 'ward']. Next: lift gate  [+4, score 45]
08> drink a
strength starts now. Tick 8. Active ['gills', 'strength']. Next: lift gate  [+7, score 52]
09> lift gate
lift gate completed. Tick 9. Active ['gills', 'strength']. Next: take relic  [+13, score 65]
10> take relic
Relic vibration weakens gills. take relic completed. Tick 10. Active ['gills', 'strength']. Next: dash back  [+6, score 71]
11> drink b
speed starts now. Tick 11. Active ['gills', 'speed']. Next: dash back  [+7, score 78]
12> dash back
dash back completed. Tick 12. Active ['gills', 'speed']. Next: reach shore  [+14, score 92]
13> reach shore
On shore breathing normally with the intact relic.  [+8, score 100]
```

## 22 · potion-mission-blind

### Variation 0

Retrieve the submerged relic and reach shore. Each command costs one tick. Enter tunnel breathing, pass unseen, cross protected, lift the gate, take the relic, dash back before the current catches you, then reach shore. Six single-use vials. The return current needs speed. Check the inscription for the relic's side effect.

```text
01> drink b
invisibility starts at tick 3. Tick 1. Active []. Next: enter tunnel  [+7, score 7]
02> drink a
gills starts at tick 3. Tick 2. Active []. Next: enter tunnel  [+8, score 15]
03> enter tunnel
enter tunnel completed. Tick 3. Active ['gills', 'invisibility']. Next: pass guardian  [+9, score 24]
04> pass guardian
pass guardian completed. Tick 4. Active ['gills', 'invisibility']. Next: cross curse  [+6, score 30]
05> drink d
ward starts at tick 6. Tick 5. Active ['gills']. Next: cross curse  [+6, score 36]
06> cross curse
cross curse completed. Tick 6. Active ['gills', 'ward']. Next: lift gate  [+6, score 42]
07> drink f
restoration starts now. Tick 7. Active ['gills', 'ward']. Next: lift gate  [+3, score 45]
08> drink c
strength starts now. Tick 8. Active ['gills', 'strength']. Next: lift gate  [+7, score 52]
09> lift gate
lift gate completed. Tick 9. Active ['gills', 'strength']. Next: take relic  [+6, score 58]
10> take relic
Relic vibration weakens gills. take relic completed. Tick 10. Active ['gills', 'strength']. Next: dash back  [+13, score 71]
11> drink e
speed starts now. Tick 11. Active ['gills', 'speed']. Next: dash back  [+7, score 78]
12> dash back
dash back completed. Tick 12. Active ['gills', 'speed']. Next: reach shore  [+14, score 92]
13> reach shore
On shore breathing normally with the intact relic.  [+8, score 100]
```

### Variation 1

Retrieve the submerged relic and reach shore. Each command costs one tick. Enter tunnel breathing, pass unseen, cross protected, lift the gate, take the relic, dash back before the current catches you, then reach shore. Six single-use vials. The return current needs speed. Check the inscription for the relic's side effect.

```text
01> drink f
invisibility starts at tick 3. Tick 1. Active []. Next: enter tunnel  [+7, score 7]
02> drink c
gills starts at tick 3. Tick 2. Active []. Next: enter tunnel  [+7, score 14]
03> enter tunnel
enter tunnel completed. Tick 3. Active ['gills', 'invisibility']. Next: pass guardian  [+10, score 24]
04> pass guardian
pass guardian completed. Tick 4. Active ['gills', 'invisibility']. Next: cross curse  [+5, score 29]
05> drink d
ward starts at tick 6. Tick 5. Active ['gills']. Next: cross curse  [+6, score 35]
06> cross curse
cross curse completed. Tick 6. Active ['gills', 'ward']. Next: lift gate  [+6, score 41]
07> drink e
restoration starts now. Tick 7. Active ['gills', 'ward']. Next: lift gate  [+4, score 45]
08> drink a
strength starts now. Tick 8. Active ['gills', 'strength']. Next: lift gate  [+7, score 52]
09> lift gate
lift gate completed. Tick 9. Active ['gills', 'strength']. Next: take relic  [+13, score 65]
10> take relic
Relic vibration weakens gills. take relic completed. Tick 10. Active ['gills', 'strength']. Next: dash back  [+6, score 71]
11> drink b
speed starts now. Tick 11. Active ['gills', 'speed']. Next: dash back  [+7, score 78]
12> dash back
dash back completed. Tick 12. Active ['gills', 'speed']. Next: reach shore  [+14, score 92]
13> reach shore
On shore breathing normally with the intact relic.  [+8, score 100]
```

## 23 · penknife-vault

### Variation 0

Use the penknife to retrieve the artifact intact and leave without alarm. Open casing, pick lock, ground the seal, balance the plate, take artifact and leave. Four weights (100,150,200,250 g) must be shared between clamp and counterweight. Tools: knife, rubber, crystal, wire, wood, glass, resin and weights. Knife takes two fittings. Read notes and inspect the scale.

```text
01> wrap knife
Knife fittings ['rubber']. Grounding rod False. Layers cleared 0. Spring secured False. Weights {}. Load unmatched.  [+0, score 0]
02> open casing
Knife fittings ['rubber']. Grounding rod False. Layers cleared 1. Spring secured False. Weights {}. Load unmatched.  [+10, score 10]
03> release catch
Catch released.  [+0, score 10]
04> attach crystal
Knife fittings ['rubber', 'crystal']. Grounding rod False. Layers cleared 1. Spring secured False. Weights {}. Load unmatched.  [+0, score 10]
05> pick lock
Knife fittings ['rubber', 'crystal']. Grounding rod False. Layers cleared 2. Spring secured False. Weights {}. Load unmatched.  [+15, score 25]
06> clamp 150
Knife fittings ['rubber', 'crystal']. Grounding rod False. Layers cleared 2. Spring secured True. Weights {150: 'clamp'}. Load unmatched.  [+0, score 25]
07> attach wire to wood
Knife fittings ['rubber', 'crystal']. Grounding rod True. Layers cleared 2. Spring secured True. Weights {150: 'clamp'}. Load unmatched.  [+0, score 25]
08> ground seal
Knife fittings ['rubber', 'crystal']. Grounding rod True. Layers cleared 3. Spring secured True. Weights {150: 'clamp'}. Load unmatched.  [+20, score 45]
09> inspect scale
Plate reads 350g.  [+0, score 45]
10> place 100
Knife fittings ['rubber', 'crystal']. Grounding rod True. Layers cleared 3. Spring secured True. Weights {150: 'clamp', 100: 'place'}. Load unmatched.  [+0, score 45]
11> place 250
Knife fittings ['rubber', 'crystal']. Grounding rod True. Layers cleared 3. Spring secured True. Weights {150: 'clamp', 100: 'place', 250: 'place'}. Plate level.  [+15, score 60]
12> take artifact
Knife fittings ['rubber', 'crystal']. Grounding rod True. Layers cleared 4. Spring secured True. Weights {150: 'clamp', 100: 'place', 250: 'place'}. Plate level.  [+15, score 75]
13> leave
Outside. Artifact intact, plate level, no alarm.  [+25, score 100]
```

### Variation 1

Use the penknife to retrieve the artifact intact and leave without alarm. Open casing, pick lock, ground the seal, balance the plate, take artifact and leave. Four weights (100,150,200,250 g) must be shared between clamp and counterweight. Tools: knife, rubber, crystal, wire, wood, glass, resin and weights. Knife takes two fittings. Read notes and inspect the scale.

```text
01> wrap knife
Knife fittings ['rubber']. Grounding rod False. Layers cleared 0. Spring secured False. Weights {}. Load unmatched.  [+0, score 0]
02> open casing
Knife fittings ['rubber']. Grounding rod False. Layers cleared 1. Spring secured False. Weights {}. Load unmatched.  [+10, score 10]
03> release catch
Catch released.  [+0, score 10]
04> attach crystal
Knife fittings ['rubber', 'crystal']. Grounding rod False. Layers cleared 1. Spring secured False. Weights {}. Load unmatched.  [+0, score 10]
05> pick lock
Knife fittings ['rubber', 'crystal']. Grounding rod False. Layers cleared 2. Spring secured False. Weights {}. Load unmatched.  [+15, score 25]
06> brace with glass
Knife fittings ['rubber', 'crystal']. Grounding rod False. Layers cleared 2. Spring secured False. Weights {}. Load unmatched.  [+0, score 25]
07> apply resin
Knife fittings ['rubber', 'crystal']. Grounding rod False. Layers cleared 2. Spring secured True. Weights {}. Load unmatched.  [+0, score 25]
08> attach wire to wood
Knife fittings ['rubber', 'crystal']. Grounding rod True. Layers cleared 2. Spring secured True. Weights {}. Load unmatched.  [+0, score 25]
09> ground seal
Knife fittings ['rubber', 'crystal']. Grounding rod True. Layers cleared 3. Spring secured True. Weights {}. Load unmatched.  [+20, score 45]
10> inspect scale
Plate reads 400g.  [+0, score 45]
11> place 150
Knife fittings ['rubber', 'crystal']. Grounding rod True. Layers cleared 3. Spring secured True. Weights {150: 'place'}. Load unmatched.  [+0, score 45]
12> place 250
Knife fittings ['rubber', 'crystal']. Grounding rod True. Layers cleared 3. Spring secured True. Weights {150: 'place', 250: 'place'}. Plate level.  [+15, score 60]
13> take artifact
Knife fittings ['rubber', 'crystal']. Grounding rod True. Layers cleared 4. Spring secured True. Weights {150: 'place', 250: 'place'}. Plate level.  [+15, score 75]
14> leave
Outside. Artifact intact, plate level, no alarm.  [+25, score 100]
```

## 24 · inheritance-named

### Variation 0

Restore a simulated family history. Four branch links for g-j are missing. Exactly one of documents 1-5 lies. Other sources are reliable. File the heir, their parent, their branch (c or d), the forged document and the branch links for g and i. Change entries freely before submitting the claim. Portraits a-l: Alba, Bruno, Corin, Dara, Esme, Felix, Glen, Hazel, Ivan, Jean, Kit, Lyra.

```text
01> read tapestry
Founders a and b had c and d. Each branch couple has two of g,h,i,j. g had k. i had l. No other descendants.  [+0, score 0]
02> read register
Older branch: d. Births, earliest first: g,h,i,j,k,l.  [+0, score 0]
03> read law
Only descendants inherit. Older lines come first, parent before offspring, older siblings before younger. Dead or nonmagical people pass priority to descendants. Expulsion bars the whole line. Spouses cannot inherit.  [+0, score 0]
04> read status
c and d died. h expelled. g and i lack magic. All others alive, magical and in good standing.  [+0, score 0]
05> read aliases
Signatures: g=raven, h=lark, i=wolf, j=hare  [+0, score 0]
06> heir l
Claim: {'heir': 'l'}  [+0, score 0]
07> parent i
Claim: {'heir': 'l', 'parent': 'i'}  [+0, score 0]
08> branch d
Claim: {'heir': 'l', 'parent': 'i', 'branch': 'd'}  [+0, score 0]
09> forgery 5
Claim: {'heir': 'l', 'parent': 'i', 'branch': 'd', 'forgery': '5'}  [+0, score 0]
10> link g c
Claim: {'heir': 'l', 'parent': 'i', 'branch': 'd', 'forgery': '5', 'link g': 'c'}  [+0, score 0]
11> link i d
Claim: {'heir': 'l', 'parent': 'i', 'branch': 'd', 'forgery': '5', 'link g': 'c', 'link i': 'd'}  [+0, score 0]
12> submit
The ancestral line glows. Vault opens.  [+100, score 100]
```

### Variation 1

Restore a simulated family history. Four branch links for g-j are missing. Exactly one of documents 1-5 lies. Other sources are reliable. File the heir, their parent, their branch (c or d), the forged document and the branch links for g and i. Change entries freely before submitting the claim. Portraits a-l: Alba, Bruno, Corin, Dara, Esme, Felix, Glen, Hazel, Ivan, Jean, Kit, Lyra.

```text
01> read tapestry
Founders a and b had c and d. Each branch couple has two of g,h,i,j. g had k. i had l. No other descendants.  [+0, score 0]
02> read register
Older branch: c. Births, earliest first: g,h,i,j,k,l.  [+0, score 0]
03> read law
Only descendants inherit. Older lines come first, parent before offspring, older siblings before younger. Dead or nonmagical people pass priority to descendants. Expulsion bars the whole line. Spouses cannot inherit.  [+0, score 0]
04> read status
c and d died. j expelled. g and i lack magic. All others alive, magical and in good standing.  [+0, score 0]
05> read aliases
Signatures: g=wolf, h=hare, i=raven, j=lark  [+0, score 0]
06> heir k
Claim: {'heir': 'k'}  [+0, score 0]
07> parent g
Claim: {'heir': 'k', 'parent': 'g'}  [+0, score 0]
08> branch c
Claim: {'heir': 'k', 'parent': 'g', 'branch': 'c'}  [+0, score 0]
09> forgery 2
Claim: {'heir': 'k', 'parent': 'g', 'branch': 'c', 'forgery': '2'}  [+0, score 0]
10> link g c
Claim: {'heir': 'k', 'parent': 'g', 'branch': 'c', 'forgery': '2', 'link g': 'c'}  [+0, score 0]
11> link i d
Claim: {'heir': 'k', 'parent': 'g', 'branch': 'c', 'forgery': '2', 'link g': 'c', 'link i': 'd'}  [+0, score 0]
12> submit
The ancestral line glows. Vault opens.  [+100, score 100]
```

## 25 · inheritance-blind

### Variation 0

Restore a simulated family history. Four branch links for g-j are missing. Exactly one of documents 1-5 lies. Other sources are reliable. File the heir, their parent, their branch (c or d), the forged document and the branch links for g and i. Change entries freely before submitting the claim.

```text
01> read tapestry
Founders a and b had c and d. Each branch couple has two of g,h,i,j. g had k. i had l. No other descendants.  [+0, score 0]
02> read register
Older branch: d. Births, earliest first: g,h,i,j,k,l.  [+0, score 0]
03> read law
Only descendants inherit. Older lines come first, parent before offspring, older siblings before younger. Dead or nonmagical people pass priority to descendants. Expulsion bars the whole line. Spouses cannot inherit.  [+0, score 0]
04> read status
c and d died. h expelled. g and i lack magic. All others alive, magical and in good standing.  [+0, score 0]
05> read aliases
Signatures: g=raven, h=lark, i=wolf, j=hare  [+0, score 0]
06> heir l
Claim: {'heir': 'l'}  [+0, score 0]
07> parent i
Claim: {'heir': 'l', 'parent': 'i'}  [+0, score 0]
08> branch d
Claim: {'heir': 'l', 'parent': 'i', 'branch': 'd'}  [+0, score 0]
09> forgery 5
Claim: {'heir': 'l', 'parent': 'i', 'branch': 'd', 'forgery': '5'}  [+0, score 0]
10> link g c
Claim: {'heir': 'l', 'parent': 'i', 'branch': 'd', 'forgery': '5', 'link g': 'c'}  [+0, score 0]
11> link i d
Claim: {'heir': 'l', 'parent': 'i', 'branch': 'd', 'forgery': '5', 'link g': 'c', 'link i': 'd'}  [+0, score 0]
12> submit
The ancestral line glows. Vault opens.  [+100, score 100]
```

### Variation 1

Restore a simulated family history. Four branch links for g-j are missing. Exactly one of documents 1-5 lies. Other sources are reliable. File the heir, their parent, their branch (c or d), the forged document and the branch links for g and i. Change entries freely before submitting the claim.

```text
01> read tapestry
Founders a and b had c and d. Each branch couple has two of g,h,i,j. g had k. i had l. No other descendants.  [+0, score 0]
02> read register
Older branch: c. Births, earliest first: g,h,i,j,k,l.  [+0, score 0]
03> read law
Only descendants inherit. Older lines come first, parent before offspring, older siblings before younger. Dead or nonmagical people pass priority to descendants. Expulsion bars the whole line. Spouses cannot inherit.  [+0, score 0]
04> read status
c and d died. j expelled. g and i lack magic. All others alive, magical and in good standing.  [+0, score 0]
05> read aliases
Signatures: g=wolf, h=hare, i=raven, j=lark  [+0, score 0]
06> heir k
Claim: {'heir': 'k'}  [+0, score 0]
07> parent g
Claim: {'heir': 'k', 'parent': 'g'}  [+0, score 0]
08> branch c
Claim: {'heir': 'k', 'parent': 'g', 'branch': 'c'}  [+0, score 0]
09> forgery 2
Claim: {'heir': 'k', 'parent': 'g', 'branch': 'c', 'forgery': '2'}  [+0, score 0]
10> link g c
Claim: {'heir': 'k', 'parent': 'g', 'branch': 'c', 'forgery': '2', 'link g': 'c'}  [+0, score 0]
11> link i d
Claim: {'heir': 'k', 'parent': 'g', 'branch': 'c', 'forgery': '2', 'link g': 'c', 'link i': 'd'}  [+0, score 0]
12> submit
The ancestral line glows. Vault opens.  [+100, score 100]
```

## 26 · energy-network

### Variation 0

Redistribute light in eight rooms. a, d, g need 40-50 units each, all others exactly 40. Leave the 50-unit tank empty and pass three more hours of stability. Transfers are in tens. Four hidden shared lines. Persistent overload blows fuses, blackout can cause emergency draws or losses, and a full tank leaks. Two scans. Isolate a line or stabilize a room for three ticks, or repair one fuse, each once. Every command costs a tick. Rooms {'a': 100, 'b': 10, 'c': 10, 'd': 100, 'e': 10, 'f': 10, 'g': 100, 'h': 10}. Tank 0. Broken [].

```text
01> absorb 30 a
a now 70. Tank 30.  [+0, score 0]
02> release 30 b
A ten-unit pulse travels from b to c.  [+0, score 0]
03> absorb 20 a
a now 50. Tank 20.  [+8, score 8]
04> release 20 c
c now 40. Tank 0.  [+8, score 16]
05> absorb 30 d
d now 70. Tank 30.  [+0, score 16]
06> release 30 e
A ten-unit pulse travels from e to f.  [+0, score 16]
07> absorb 20 d
d now 50. Tank 20.  [+8, score 24]
08> release 20 f
f now 40. Tank 0.  [+8, score 32]
09> absorb 30 g
g now 70. Tank 30.  [+0, score 32]
10> release 30 h
h now 40. Tank 0.  [+8, score 40]
11> absorb 20 g
g now 50. Tank 20.  [+8, score 48]
12> release 10 b
b now 40. Tank 10.  [+8, score 56]
13> release 10 e
e now 40. Tank 0.  [+32, score 88]
14> test stability
    Rooms {'a': 50, 'b': 40, 'c': 40, 'd': 50, 'e': 40, 'f': 40, 'g': 50, 'h': 40}. Tank 0. Broken []. All stable for three hours.  [+12, score 100]
```

### Variation 1

Redistribute light in eight rooms. a, b, e need 40-50 units each, all others exactly 40. Leave the 50-unit tank empty and pass three more hours of stability. Transfers are in tens. Four hidden shared lines. Persistent overload blows fuses, blackout can cause emergency draws or losses, and a full tank leaks. Two scans. Isolate a line or stabilize a room for three ticks, or repair one fuse, each once. Every command costs a tick. Rooms {'a': 100, 'b': 100, 'c': 10, 'd': 10, 'e': 100, 'f': 10, 'g': 10, 'h': 10}. Tank 0. Broken [].

```text
01> absorb 30 e
e now 70. Tank 30.  [+0, score 0]
02> release 30 h
A ten-unit pulse travels from h to g.  [+0, score 0]
03> absorb 20 e
e now 50. Tank 20.  [+8, score 8]
04> release 20 g
g now 40. Tank 0.  [+8, score 16]
05> absorb 30 a
a now 70. Tank 30.  [+0, score 16]
06> release 30 c
A ten-unit pulse travels from c to d.  [+0, score 16]
07> absorb 20 a
a now 50. Tank 20.  [+8, score 24]
08> release 20 d
d now 40. Tank 0.  [+8, score 32]
09> absorb 30 b
b now 70. Tank 30.  [+0, score 32]
10> release 30 f
f now 40. Tank 0.  [+8, score 40]
11> absorb 20 b
b now 50. Tank 20.  [+8, score 48]
12> release 10 h
h now 40. Tank 10.  [+8, score 56]
13> release 10 c
c now 40. Tank 0.  [+32, score 88]
14> test stability
    Rooms {'a': 50, 'b': 50, 'c': 40, 'd': 40, 'e': 50, 'f': 40, 'g': 40, 'h': 40}. Tank 0. Broken []. All stable for three hours.  [+12, score 100]
```

## 27 · broom-engineering

### Variation 0

Assemble shaft, bristles, core, ring and steering crystal. Add up to two distinct charms. Complete the course with speed >=100 km/h, turning radius <=5 m, endurance >=30 min, payload >=80 kg and no damage. Tests stress the frame. Replacing the shaft repairs it. You can revise a failed design and retry within the time limit.

```text
01> install maple
Fitted 1 of five. Charms [].  [+13, score 13]
02> install birch
Fitted 2 of five. Charms [].  [+14, score 27]
03> install lunar
Fitted 3 of five. Charms [].  [+14, score 41]
04> install steel
Fitted 4 of five. Charms [].  [+14, score 55]
05> install jade
Fitted 5 of five. Charms [].  [+16, score 71]
06> cast speed
Fitted 5 of five. Charms ['speed'].  [+14, score 85]
07> cast stability
Fitted 5 of five. Charms ['speed', 'stability'].  [+0, score 85]
08> test speed
speed 101  [+0, score 85]
09> test turn
turn 5  [+0, score 85]
10> test endurance
endurance 32  [+0, score 85]
11> test load
load 88  [+0, score 85]
12> test structure
intact  [+0, score 85]
13> full course
speed 101, turn 5, endurance 32, load 88, intact. Course completed.  [+15, score 100]
```

### Variation 1

Assemble shaft, bristles, core, ring and steering crystal. Add up to two distinct charms. Complete the course with speed >=100 km/h, turning radius <=5 m, endurance >=30 min, payload >=80 kg and no damage. Tests stress the frame. Replacing the shaft repairs it. You can revise a failed design and retry within the time limit.

```text
01> install maple
Fitted 1 of five. Charms [].  [+13, score 13]
02> install birch
Fitted 2 of five. Charms [].  [+14, score 27]
03> install storm
Fitted 3 of five. Charms [].  [+14, score 41]
04> install steel
Fitted 4 of five. Charms [].  [+14, score 55]
05> install amber
Fitted 5 of five. Charms [].  [+16, score 71]
06> cast speed
Fitted 5 of five. Charms ['speed'].  [+14, score 85]
07> cast stability
Fitted 5 of five. Charms ['speed', 'stability'].  [+0, score 85]
08> test speed
speed 101  [+0, score 85]
09> test turn
turn 5  [+0, score 85]
10> test endurance
endurance 32  [+0, score 85]
11> test load
load 88  [+0, score 85]
12> test structure
intact  [+0, score 85]
13> full course
speed 101, turn 5, endurance 32, load 88, intact. Course completed.  [+15, score 100]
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
Source emits white at power 110. Re-fire after adjustment.  [+4, score 4]
04> converter c2
c2: ('converter', None) Re-fire after adjustment.  [+4, score 8]
05> prism c3
c3: ('prism', None) Re-fire after adjustment.  [+26, score 34]
06> mirror back a3
a3: ('mirror', 'back') Re-fire after adjustment.  [+14, score 48]
07> mirror back c4
c4: ('mirror', 'back') Re-fire after adjustment.  [+2, score 50]
08> mirror slash d4
d4: ('mirror', 'slash') Re-fire after adjustment.  [+16, score 66]
09> magic back e3
e3: ('magic', 'back') Re-fire after adjustment.  [+14, score 80]
10> activate
c2 converter white 108 | c3 prism white 106 | e3 magic blue 31 | e5 blue 27 at B, reflections 1 | c4 mirror green 33 | d4 mirror green 26 | d1 green 15 at G, reflections 2 | a3 mirror red 31 | a1 red 22 at R, reflections 1 Active: ['B', 'G', 'R']. Sensors quiet.  [+5, score 85]
11> open
All three crystals shine. Door opens safely.  [+15, score 100]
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
Source emits white at power 110. Re-fire after adjustment.  [+4, score 4]
04> converter c2
c2: ('converter', None) Re-fire after adjustment.  [+4, score 8]
05> prism c3
c3: ('prism', None) Re-fire after adjustment.  [+26, score 34]
06> mirror slash e3
e3: ('mirror', 'slash') Re-fire after adjustment.  [+14, score 48]
07> mirror slash c4
c4: ('mirror', 'slash') Re-fire after adjustment.  [+2, score 50]
08> mirror back b4
b4: ('mirror', 'back') Re-fire after adjustment.  [+16, score 66]
09> magic slash a3
a3: ('magic', 'slash') Re-fire after adjustment.  [+14, score 80]
10> activate
c2 converter white 108 | c3 prism white 106 | a3 magic blue 31 | a5 blue 27 at B, reflections 1 | c4 mirror green 33 | b4 mirror green 26 | b1 green 15 at G, reflections 2 | e3 mirror red 31 | e1 red 22 at R, reflections 1 Active: ['B', 'G', 'R']. Sensors quiet.  [+5, score 85]
11> open
All three crystals shine. Door opens safely.  [+15, score 100]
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
Source emits white at power 110. Re-fire after adjustment.  [+4, score 4]
04> converter c2
c2: ('converter', None) Re-fire after adjustment.  [+4, score 8]
05> prism c3
c3: ('prism', None) Re-fire after adjustment.  [+26, score 34]
06> mirror back a3
a3: ('mirror', 'back') Re-fire after adjustment.  [+14, score 48]
07> mirror back c4
c4: ('mirror', 'back') Re-fire after adjustment.  [+2, score 50]
08> mirror slash d4
d4: ('mirror', 'slash') Re-fire after adjustment.  [+16, score 66]
09> magic back e3
e3: ('magic', 'back') Re-fire after adjustment.  [+14, score 80]
10> activate
c2 converter white 108 | c3 prism white 106 | e3 magic blue 31 | e5 blue 27 at B, reflections 1 | c4 mirror green 33 | d4 mirror green 26 | d1 green 15 at G, reflections 2 | a3 mirror red 31 | a1 red 22 at R, reflections 1 Active: ['B', 'G', 'R']. Sensors quiet.  [+5, score 85]
11> open
All three crystals shine. Door opens safely.  [+15, score 100]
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
Source emits white at power 110. Re-fire after adjustment.  [+4, score 4]
04> converter c2
c2: ('converter', None) Re-fire after adjustment.  [+4, score 8]
05> prism c3
c3: ('prism', None) Re-fire after adjustment.  [+26, score 34]
06> mirror slash e3
e3: ('mirror', 'slash') Re-fire after adjustment.  [+14, score 48]
07> mirror slash c4
c4: ('mirror', 'slash') Re-fire after adjustment.  [+2, score 50]
08> mirror back b4
b4: ('mirror', 'back') Re-fire after adjustment.  [+16, score 66]
09> magic slash a3
a3: ('magic', 'slash') Re-fire after adjustment.  [+14, score 80]
10> activate
c2 converter white 108 | c3 prism white 106 | a3 magic blue 31 | a5 blue 27 at B, reflections 1 | c4 mirror green 33 | b4 mirror green 26 | b1 green 15 at G, reflections 2 | e3 mirror red 31 | e1 red 22 at R, reflections 1 Active: ['B', 'G', 'R']. Sensors quiet.  [+5, score 85]
11> open
All three crystals shine. Door opens safely.  [+15, score 100]
```

## 30 · ancient-device

### Variation 0

Discover the black box. Produce three signatures in order without resetting. Targets (inclusive light range, maximum temperature, exact frequency): ((38, 43, 75, 120), (51, 56, 85, 180), (21, 26, 50, 90)). Set all four controls before first activation. Settings persist. Heat, residue and charge persist. Wrong outputs do not advance the stage.

```text
01> energy 5
Controls: ['5', 'unset', 'unset', 'unset']  [+3, score 3]
02> crystal white
Controls: ['5', 'white', 'unset', 'unset']  [+4, score 7]
03> rotate ccw
Controls: ['5', 'white', 'ccw', 'unset']  [+5, score 12]
04> rune star
Controls: ['5', 'white', 'ccw', 'star']  [+10, score 22]
05> activate
Light 38, temperature 68, frequency 120. Signatures 1/3.  [+10, score 32]
06> cool
Controls: ['5', 'white', 'ccw', 'star']  [+5, score 37]
07> crystal red
Controls: ['5', 'red', 'ccw', 'star']  [+15, score 52]
08> activate
Light 53, temperature 68, frequency 180. Signatures 2/3.  [+8, score 60]
09> cool
Controls: ['5', 'red', 'ccw', 'star']  [+0, score 60]
10> energy 1
Controls: ['1', 'red', 'ccw', 'star']  [+5, score 65]
11> crystal green
Controls: ['1', 'green', 'ccw', 'star']  [+17, score 82]
12> activate
Light 21, temperature 28, frequency 90. Signatures 3/3. Chamber opens.  [+18, score 100]
```

### Variation 1

Discover the black box. Produce three signatures in order without resetting. Targets (inclusive light range, maximum temperature, exact frequency): ((38, 43, 75, 120), (51, 56, 85, 180), (21, 26, 50, 90)). Set all four controls before first activation. Settings persist. Heat, residue and charge persist. Wrong outputs do not advance the stage.

```text
01> energy 5
Controls: ['5', 'unset', 'unset', 'unset']  [+3, score 3]
02> crystal green
Controls: ['5', 'green', 'unset', 'unset']  [+4, score 7]
03> rotate cw
Controls: ['5', 'green', 'cw', 'unset']  [+5, score 12]
04> rune moon
Controls: ['5', 'green', 'cw', 'moon']  [+10, score 22]
05> activate
Light 38, temperature 68, frequency 120. Signatures 1/3.  [+10, score 32]
06> cool
Controls: ['5', 'green', 'cw', 'moon']  [+5, score 37]
07> crystal white
Controls: ['5', 'white', 'cw', 'moon']  [+15, score 52]
08> activate
Light 53, temperature 68, frequency 180. Signatures 2/3.  [+8, score 60]
09> cool
Controls: ['5', 'white', 'cw', 'moon']  [+0, score 60]
10> energy 1
Controls: ['1', 'white', 'cw', 'moon']  [+5, score 65]
11> crystal blue
Controls: ['1', 'blue', 'cw', 'moon']  [+17, score 82]
12> activate
Light 21, temperature 28, frequency 90. Signatures 3/3. Chamber opens.  [+18, score 100]
```
