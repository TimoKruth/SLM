"""Private, paired transfer exam. The worker receives only shuffled user text."""

import random
from collections import Counter

from benchmark_eval.tasks import normalized
from screening.prepare import need
from slm.breadth import BENCHMARK47_FAMILIES

CHOICE = 'Reply only with the letter of the correct option.'
SHORT = 'Reply only with the answer (one name or integer, no units).'
NAMES = 'Ada Ben Cora Diego Eva Finn Greta Hugo Iris Joel Kira Leon Mira Noor Omar Pia Rosa Theo Vera Yan Zora'.split()
ITEMS = 'posters lanterns notebooks tickets scarves marbles badges baskets cables speakers'.split()
PLACES = 'Oslo Riga Lima Bern Kyoto Tunis Accra Sofia Perth Milan'.split()

# Each row supplies a distinct context with four possible associations.
BANKS = {
    'factual_knowledge': [
        ('Which capital belongs to', 'Japan=Tokyo|Peru=Lima|Canada=Ottawa|Kenya=Nairobi'),
        ('Who wrote', 'Hamlet=Shakespeare|Emma=Austen|Oliver Twist=Dickens|The Odyssey=Homer'),
        ('Which element has symbol', 'K=potassium|Na=sodium|Ag=silver|Au=gold'),
        (
            'Which planet is known for',
            'the Great Red Spot=Jupiter|its spectacular system of bright rings=Saturn|Olympus Mons=Mars|being closest to the Sun=Mercury',
        ),
        ('Which country contains', 'Kyoto=Japan|Porto=Portugal|Marseille=France|Dresden=Germany'),
        (
            'Who painted',
            'Guernica=Picasso|The Starry Night=van Gogh|The Last Supper in Milan=da Vinci|The Birth of Venus in the Uffizi=Botticelli',
        ),
        ('Which river flows through', 'London=Thames|Paris=Seine|Vienna=Danube|Cairo=Nile'),
        ('Which country uses the', 'yen=Japan|baht=Thailand|zloty=Poland|forint=Hungary'),
        (
            'Which instrument is associated with',
            'a sliding brass tube for pitch=trombone|88 black and white keys=piano|a double reed and high orchestral tuning A=oboe|six strings and frets in its standard classical form=guitar',
        ),
        (
            'In which sport would you encounter',
            'a scrum at the World Cup=rugby|a wicket=cricket|the pommel horse=gymnastics|a stone sliding toward the house on ice=curling',
        ),
    ],
    'medical_knowledge': [
        (
            'Which organ normally',
            'produces bile=liver|stores bile=gallbladder|pumps blood=heart|stores urine=bladder',
        ),
        (
            'Which vitamin deficiency classically causes',
            'scurvy=vitamin C|beriberi=vitamin B1|nutritional rickets from low sunshine=vitamin D|night blindness from lack of retinol=vitamin A',
        ),
        ('Which bone is in the', 'thigh=femur|upper arm=humerus|shin=tibia|kneecap=patella'),
        (
            'Which specialty focuses on the',
            'skin=dermatology|kidneys=nephrology|eyes=ophthalmology|heart=cardiology',
        ),
        (
            'Which term means an abnormally low level of',
            'blood glucose=hypoglycemia|blood sodium=hyponatremia|blood potassium=hypokalemia|blood calcium=hypocalcemia',
        ),
        (
            'Which device directly measures',
            'body temperature=thermometer|arterial blood pressure using a cuff=sphygmomanometer|air volumes during forced expiration=spirometer|electrical activity of the heart=electrocardiograph',
        ),
        (
            'Which infectious agent causes',
            'malaria=Plasmodium|tuberculosis=Mycobacterium tuberculosis|AIDS=HIV|chickenpox=varicella-zoster virus',
        ),
        (
            'Which structure connects',
            'muscle to bone=tendon|bone to bone across a joint=ligament|the throat to the stomach=esophagus|the kidney to the bladder=ureter',
        ),
        (
            'Which component of blood primarily',
            'transports oxygen=red cells|forms the initial plug at a vessel injury=platelets|carries dissolved proteins as the liquid phase=plasma|defends against pathogens as immune cells=white cells',
        ),
        (
            'Which hormone is best known for',
            'lowering blood glucose=insulin|stimulating red cell production=erythropoietin|promoting water retention at renal collecting ducts=vasopressin|triggering milk ejection=oxytocin',
        ),
    ],
    'language_meaning': [
        (
            'Which sense of bank fits',
            'a muddy bank beside a stream=shore|a bank approving a loan=lender|a bank of switches=array|a plane entering a steep bank=tilt',
        ),
        ('Which word most nearly means', 'scarce=rare|rapid=fast|silent=quiet|fragile=delicate'),
        ('Which is the opposite of', 'expand=contract|accept=reject|ascend=descend|conceal=reveal'),
        (
            'What does the idiom mean here',
            'the quiz was a piece of cake=easy|she spilled the beans=disclosed a secret|he was under the weather=ill|they called it a day=stopped working',
        ),
        (
            'Which sense of light fits',
            'a light suitcase=low weight|a light blue wall=pale|a light from a lamp=illumination|to light a candle=ignite',
        ),
        (
            'Which word completes the phrase',
            'a flock of=sheep|a swarm of=bees|a deck of=cards|a bouquet of=flowers',
        ),
        (
            'Which word is closest to the meaning of',
            'reluctant=hesitant|elated=delighted|furious=enraged|weary=tired',
        ),
        (
            'What does the prefix indicate in',
            'rewrite=again|preview=before|postwar=after|misread=incorrectly',
        ),
        ('Which word is an antonym of', 'ancient=modern|shallow=deep|narrow=wide|temporary=permanent'),
        (
            'Which word describes someone who',
            'writes poems=poet|designs buildings=architect|translates speech live=interpreter|repairs water pipes=plumber',
        ),
    ],
    'commonsense_and_social': [
        (
            'What would best help someone who needs to',
            'dry wet hands=towel|cut wrapping paper=scissors|fasten a screw=screwdriver|see in a dark cellar=flashlight',
        ),
        (
            'Which response fits a friend who just',
            'won a prize=congratulations|lost a loved one=my condolences|thanked you for a favor=you are welcome|sneezed=bless you',
        ),
        (
            'Which item should a traveler use to',
            'unlock a hotel room with a card reader=keycard|keep rain off outdoors=umbrella|prove identity at a border=passport|carry clothes in the hold=suitcase',
        ),
        (
            'Which place is most useful to someone wanting to',
            'borrow books=library|mail a parcel=post office|watch a film on a big screen=cinema|buy a loaf of bread=bakery',
        ),
        (
            'What is most likely if someone',
            'leaves ice cream in the sun=melting|drops a glass onto concrete=breaking|leaves a wet shirt in a warm breeze=drying|puts water in a working freezer overnight=freezing',
        ),
        (
            'What helps most when',
            'a soup needs stirring=spoon|a potato needs its skin removed=peeler|a cake needs baking=oven|pasta needs draining=colander',
        ),
        (
            'Which person should be called to',
            'fix a leaking tap=plumber|replace a broken window pane=glazier|make a duplicate key=locksmith|adjust the length of a suit=tailor',
        ),
        (
            'What would be most considerate when',
            'a baby nearby is asleep=speak softly|someone is carrying heavy boxes=offer to help|you accidentally stepped on a foot=apologize|you received a thoughtful gift=say thank you',
        ),
        (
            'What would you normally wear to',
            'protect hands from cold=gloves|protect eyes from glaring sun=sunglasses|keep feet dry in puddles=rain boots|protect your head while cycling=helmet',
        ),
        (
            'Which item is typically needed to',
            'erase pencil marks=eraser|attach loose pages with a metal fastener=stapler|draw a straight line=ruler|apply paint to a wall=roller',
        ),
    ],
    'science_and_causality': [
        (
            'Which change of state occurs when',
            'ice becomes water=melting|water becomes ice=freezing|steam becomes liquid=condensation|dry ice turns directly to gas=sublimation',
        ),
        (
            'Which force best explains',
            'a dropped apple falling=gravity|a magnet attracting iron=magnetism|brakes slowing a bicycle through rubbing=friction|a cork rising underwater=buoyancy',
        ),
        (
            'Which gas is',
            'the most abundant in dry air=nitrogen|released by oxygenic photosynthesis=oxygen|taken up for carbon fixation=carbon dioxide|the lightest element=hydrogen',
        ),
        (
            'Which instrument is designed to measure',
            'atmospheric pressure=barometer|wind speed=anemometer|air humidity=hygrometer|earthquake motion=seismometer',
        ),
        ('Which quantity has the SI unit', 'joule=energy|watt=power|newton=force|ampere=electric current'),
        (
            'Which phenomenon explains',
            'a reflected image in a mirror=reflection|a pencil looking bent in water=refraction|waves spreading after a narrow slit=diffraction|two coherent waves cancelling=interference',
        ),
        (
            'Which body in our solar system',
            'supplies most of the solar system’s light=Sun|orbits Earth as a natural satellite=Moon|has liquid oceans on its surface today=Earth|has the shortest orbital period of any planet=Mercury',
        ),
        (
            'Which part of a flowering plant typically',
            'absorbs water from soil=root|attracts insects with colorful petals=flower|contains the embryo after fertilization and maturation=seed|performs most photosynthesis in a broadleaf tree=leaf',
        ),
        (
            'Which energy source specifically relies on',
            'moving air=wind|sunlight striking photovoltaic panels=solar|flowing water turning a dam turbine=hydroelectric|heat from deep rock=geothermal',
        ),
        (
            'Which material would be most suitable for',
            'conducting current in ordinary wiring=copper|a clear rigid window pane=glass|an elastic balloon=latex|a very absorbent disposable towel=paper',
        ),
    ],
}


def associations(rng, family):
    for stem, row in BANKS[family]:
        facts = [part.split('=') for part in row.split('|')]
        rng.shuffle(facts)
        for start in (0, 2):
            yield [(f'{stem} {q}?', a) for q, a in facts[start : start + 2]], [a for _, a in facts]


def scenarios(rng, family):
    if family in BANKS:
        yield from associations(rng, family)
        return
    authors = rng.sample(NAMES, 20)
    numbers = rng.sample(range(11, 94), 20)
    for i, (a, x) in enumerate(zip(authors, numbers, strict=True)):
        b, c, d = rng.sample([n for n in NAMES if n != a], 3)
        y, z, w = rng.sample([n for n in range(11, 94) if n != x], 3)
        item = rng.choice(ITEMS)
        city, other = rng.sample(PLACES, 2)
        form = i % 4
        choices = []
        if family == 'programming_and_queries':
            nums = [x, y, z, w]
            pair = [
                [(f'In Python 3, what does print({nums}[{j}]) output?', nums[j]) for j in (1, -1)],
                [(f'What is the Python 3 value of sum({nums}[:{j}])?', sum(nums[:j])) for j in (2, 3)],
                [
                    (
                        f'Table stock has a single column n with values {nums}. What is SELECT {fn}(n) FROM stock?',
                        v,
                    )
                    for fn, v in [('MIN', min(nums)), ('MAX', max(nums))]
                ],
                [
                    (f'In Python 3, what does print(({x} * 3 + {j}) % 10) output?', (x * 3 + j) % 10)
                    for j in (y, y + 1)
                ],
            ][form]
        elif family == 'mathematics':
            pair = [
                [
                    (
                        f'{a} has {x} boxes of {n} {item} each and gives away {z} {item}. How many remain?',
                        x * n - z,
                    )
                    for n in (y, y + 1)
                ],
                [
                    (
                        f'A train leaves {city} with {x} passengers. At {other}, 7 get off and {n} get on. How many are aboard now?',
                        x - 7 + n,
                    )
                    for n in (y, z)
                ],
                [
                    (
                        f'Warehouse count of {item}.\nTable:\nDepot | Count\n{city} | {x}\n{other} | {n}\n\nQuestion: What is the total?',
                        x + n,
                    )
                    for n in (y, z)
                ],
                [
                    (f'{a} shares {x * n} {item} equally among {x} clubs. How many does each club get?', n)
                    for n in (y, z)
                ],
            ][form]
        elif family == 'reading_and_extraction':
            pair = [
                [
                    (
                        f'Passage: {a} sent {x} {item} to {b} and {y} to {c}.\nQuestion: How many did {j} receive?',
                        n,
                    )
                    for j, n in [(b, x), (c, y)]
                ],
                [
                    (
                        f'Passage: {a} replaced {b} as manager in {city}. {c} stayed on as deputy.\nQuestion: Who was the {t} manager?',
                        n,
                    )
                    for t, n in [('previous', b), ('new', a)]
                ],
                [
                    (
                        f'Passage: The {city} collection opened in {1900 + n}. The {x} {item} were added later.\nQuestion: When did the collection open?',
                        1900 + n,
                    )
                    for n in (y, z)
                ],
                [
                    (
                        f'Passage: {a} left for {city} via {other}. {b} stayed home.\nQuestion: What was the {t} city on the journey?',
                        n,
                    )
                    for t, n in [('intermediate', other), ('destination', city)]
                ],
            ][form]
        elif family == 'multilingual_reading':
            pair = [
                [
                    (f'{a} hat {x} Bücher. {b} hat {y}. Wie viele hat {who}?', n)
                    for who, n in [(a, x), (b, y)]
                ],
                [
                    (f'{a} vive en {city} y {b} vive en {other}. ¿Dónde vive {who}?', v)
                    for who, v in [(a, city), (b, other)]
                ],
                [
                    (f'{a} a acheté {x} livres et {b} en a acheté {y}. Combien de livres a acheté {who} ?', v)
                    for who, v in [(a, x), (b, y)]
                ],
                [
                    (f'{a} mora em {city} e {b} mora em {other}. Quem mora em {place}?', v)
                    for place, v in [(city, a), (other, b)]
                ],
            ][form]
        elif family == 'entailment':
            choices = ['entailed', 'contradicted', 'unknown', 'inconsistent premises']
            base = f'{a} owns exactly {x} {item}. {b} owns more {item} than {a}.'
            claims = [
                (f'{b} owns more than {x} {item}.', 'entailed'),
                (f'{b} owns fewer than {x} {item}.', 'contradicted'),
                (f'{c} owns {z} {item}.', 'unknown'),
                (f'{a} owns {x + 1} {item}.', 'contradicted'),
            ]
            pair = [
                (f'Premises: {base}\nClaim: {q}\nHow does the claim relate to the premises?', v)
                for q, v in [claims[form], claims[(form + 1) % 4]]
            ]
        elif family == 'logical_reasoning':
            choices = [a, b, c, d]
            base = [
                f'{b} finished before {c}. {d} finished after {c}. {a} finished before {b}.',
                f'{c} is shorter than {b} but taller than {d}. {b} is shorter than {a}.',
                f'{b} is older than {c}. {a} is older than {b}. {d} is younger than {c}.',
                f'{b} is east of {a} and west of {c}. {d} is east of {c}.',
            ][form]
            order = [
                ['first', 'last'],
                ['tallest', 'shortest'],
                ['oldest', 'youngest'],
                ['furthest west', 'furthest east'],
            ][form]
            pair = [(f'{base} Who is {t} among these four?', v) for t, v in zip(order, [a, d], strict=True)]
        elif family == 'dialogue':
            choices = [a, b, c, d]
            pair = [
                (
                    f'{a}: Can you deliver the {item} to {city}, {b}?\n{b}: I cannot. Ask {c} or {d}.\n{j}: I will take them.\n{a}: Agreed.\nWho agreed to make the delivery?',
                    j,
                )
                for j in (c, d)
            ]
            if form == 1:
                pair = [
                    (
                        f'{a}: I have a spare ticket to {city}.\n{b}: I already have one.\n{j}: May I take it?\n{a}: Yes, it is yours.\nWho gets the spare ticket?',
                        j,
                    )
                    for j in (c, d)
                ]
            if form == 2:
                pair = [
                    (
                        f'{a}: Who has the key?\n{b}: I handed it to {c}.\n{c}: I passed it to {j}.\nWho received it last?',
                        j,
                    )
                    for j in (a, d)
                ]
            if form == 3:
                pair = [
                    (
                        f'{a}: We need a driver and a guide in {city}.\n{b}: I will drive.\n{j}: I can guide the group.\nWho volunteered as guide?',
                        j,
                    )
                    for j in (c, d)
                ]
        elif family == 'summarization':
            choices = [
                f'{person} will send {item} to {place}' for person in (a, b) for place in (city, other)
            ]
            if form % 2:
                choices = [
                    f'{person} will collect {item} in {place}' for person in (a, b) for place in (city, other)
                ]
                pair = [
                    (
                        f'{a}: I can pick up the {item} in {city}.\n{b}: I will do it instead. Which office?\n{a}: The one in {place}.\nWhich summary captures the final decision?',
                        f'{b} will collect {item} in {place}',
                    )
                    for place in (city, other)
                ]
                yield pair, choices
                continue
            pair = [
                (
                    f'{a}: Shall I send the {item} to {city}?\n{b}: The address changed to {other}.\n{a}: Who will ship them?\n{j}: I will.\nWhich summary captures the final decision?',
                    f'{j} will send {item} to {other}',
                )
                for j in (a, b)
            ]
        else:
            raise ValueError(family)
        yield [(q, str(v)) for q, v in pair], choices


def generate(seed):
    rng = random.Random(seed)
    rows = []
    for family in BENCHMARK47_FAMILIES:
        groups = list(scenarios(rng, family))
        need(len(groups) == 20, 'Family coverage')
        positions = [(j, (j + k) % 4) for k in (1, 2, 3, 1, 3) for j in range(4)]
        rng.shuffle(positions)
        for i, (pair, choices) in enumerate(groups):
            need(len(pair) == 2 and pair[0][1] != pair[1][1], 'Pair must change answer')
            rng.shuffle(pair)
            rng.shuffle(choices)
            if choices:
                for pos, (_, correct) in zip(positions[i], pair, strict=True):
                    j = choices.index(correct)
                    choices[pos], choices[j] = choices[j], choices[pos]
            need(not choices or len(set(choices)) == len(choices) == 4, 'Bad options')
            for q, value in pair:
                need(not choices or value in choices, 'Missing correct option')
                block = ''.join(f'\n{label}. {v}' for label, v in zip('ABCD', choices))
                text = q + block + '\n\n' + (CHOICE if choices else SHORT)
                rows.append((text, dict(family=family, group=f'{family}-{i}', choices=choices, value=value)))
    rng.shuffle(rows)
    need(len(set(normalized(t) for t, _ in rows)) == len(rows) == 520, 'Duplicate exam prompts')
    need(set(Counter(k['group'] for _, k in rows).values()) == {2}, 'Missing pair')
    return [
        dict(id=str(i), source='challenge', kind='external', prompt=t) for i, (t, _) in enumerate(rows)
    ], [k for _, k in rows]
