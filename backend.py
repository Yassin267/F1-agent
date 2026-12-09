import re
import unicodedata
import logging
from pathlib import Path
from dataclasses import dataclass, field

# label: required slots, rule, training examples, deterministic query
SPECS = {
'driver_points': (['driver'], r'\b(?:points?|score[ds]?)\b', ['driver season score','total points earned by a racer'], 'MATCH (x:Result)-[:BY_DRIVER]->(d:Driver), (x)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season) WHERE d.driverId=$driver AND ($lo IS NULL OR s.year >= $lo) AND ($hi IS NULL OR s.year <= $hi) RETURN d.forename+" "+d.surname AS Driver, sum(x.points) AS Points, count(CASE WHEN x.position=1 THEN 1 END) AS Wins, count(x) AS Entries, false AS Includes_Sprint_Points'),
'driver_podiums': (['driver'], r'\b(?:podiums?|top[ -](?:three|3))\b', ['count top three finishes','driver podium record'], 'MATCH (x:Result)-[:BY_DRIVER]->(d:Driver), (x)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season) WHERE d.driverId=$driver AND ($lo IS NULL OR s.year >= $lo) AND ($hi IS NULL OR s.year <= $hi) RETURN d.forename+" "+d.surname AS Driver, count(CASE WHEN x.position IN [1,2,3] THEN 1 END) AS Podiums, count(x) AS Entries'),
'circuit_wins': (['driver','circuit'], r'\b(?:wins?|victor(?:y|ies)|won)\b', ['driver victories at a track','number of wins at a circuit'], 'MATCH (x:Result)-[:BY_DRIVER]->(d:Driver), (x)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit) WHERE d.driverId=$driver AND c.circuitId=$circuit AND ($lo IS NULL OR r.year >= $lo) AND ($hi IS NULL OR r.year <= $hi) RETURN d.forename+" "+d.surname AS Driver,c.circuit_name AS Circuit,count(CASE WHEN x.position=1 THEN 1 END) AS Wins,count(x) AS Entries'),
'constructor_reliability': (['constructor'], r'\b(?:reliab\w*|classified|finish(?:ing)? (?:rate|percentage)|completion rate|(?:percentage|share) of races (?:finished|completed|.{1,60}?\bfinish(?:ed)?|.{1,60}?\bcomplete(?:d)?))\b', ['team reliability rate','share of classified team entries'], 'MATCH (x:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor), (x)-[:HAS_STATUS]->(t:Status), (x)-[:FOR_RACE]->(r:Race) WHERE c.constructorId=$constructor AND ($lo IS NULL OR r.year >= $lo) AND ($hi IS NULL OR r.year <= $hi) WITH c,count(DISTINCT x) AS Entries,count(DISTINCT CASE WHEN t.status="Finished" OR t.status STARTS WITH "+" THEN x END) AS Classified RETURN c.constructor_name AS Constructor,Entries,Classified,CASE WHEN Entries > 0 THEN toFloat(Classified)/Entries END AS Reliability,CASE WHEN Entries > 0 THEN 100.0*Classified/Entries END AS Classified_Entry_Percentage'),
'head_to_head': (['driver','driver2'], r'\b(?:finished ahead|ahead more often|head[ -]to[ -]head|teammates?|versus|vs|beat|compare)\b', ['compare teammates finishing order','which teammate beat the other'], """
MATCH (a:Result)-[:BY_DRIVER]->(d:Driver),(b:Result)-[:BY_DRIVER]->(e:Driver),
      (a)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(b),
      (a)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(b)
WHERE d.driverId=$driver AND e.driverId=$driver2
  AND ($constructor IS NULL OR c.constructorId=$constructor)
  AND ($lo IS NULL OR r.year >= $lo) AND ($hi IS NULL OR r.year <= $hi)
WITH r,d,e,c,min(CASE WHEN a.positionOrder > 0 THEN a.positionOrder END) AS ap,
     min(CASE WHEN b.positionOrder > 0 THEN b.positionOrder END) AS bp
WITH r,d,e,collect({name:c.constructor_name, ap:ap, bp:bp}) AS matches
WITH d,e,CASE WHEN size(matches)=1 THEN matches[0].name END AS Constructor,
     CASE WHEN size(matches)=1 THEN matches[0].ap END AS ap,
     CASE WHEN size(matches)=1 THEN matches[0].bp END AS bp,
     size(matches)>1 AS ambiguous
RETURN d.forename+" "+d.surname AS Driver,e.forename+" "+e.surname AS Other,Constructor,
       count(*) AS Shared_Races,count(CASE WHEN ap IS NOT NULL AND bp IS NOT NULL THEN 1 END) AS Compared_Races,
       count(CASE WHEN ap<bp THEN 1 END) AS Driver_Ahead,count(CASE WHEN bp<ap THEN 1 END) AS Other_Ahead,
       count(CASE WHEN ap=bp THEN 1 END) AS Ties,
       count(CASE WHEN (ap IS NULL OR bp IS NULL) AND NOT ambiguous THEN 1 END) AS Missing_Finishing_Order,
       count(CASE WHEN ambiguous THEN 1 END) AS Ambiguous_Shared_Constructor
ORDER BY Constructor
"""),
'race_podium': (['race'], r'\b(?:who won|winner|runner[ -]up|second place|third place|race podium|(?:complete|full) podium|(?:podium|top[ -]three|top 3) (?:at|in|of|for)|(?:finished|came|placed) (?:on the podium|first|second|third|[123](?:st|nd|rd)))\b', ['race winner and runners up','grand prix finishing podium'], 'MATCH (x:Result)-[:FOR_RACE]->(r:Race),(x)-[:BY_DRIVER]->(d:Driver) WHERE r.raceId=$race AND x.position IN [1,2,3] RETURN d.forename+" "+d.surname AS Driver,x.position AS Position,r.name AS Race,r.year AS Year ORDER BY Position,Driver'),
'circuit_location': (['circuit'], r'\b(?:location|host(?:ing)? (?:city|country)|(?:which|what) (?:city|country)|where (?:is|are|was|were|does))\b', ['where is a track located','circuit host country'], 'MATCH (c:Circuit) WHERE c.circuitId=$circuit RETURN c.circuit_name AS Circuit,c.circuit_loc AS City,c.circuit_country AS Country'),
'pole_positions': (['driver','years'], r'\bpoles?\b|qualified first', ['driver qualifying poles','number of pole positions'], 'MATCH (q:Qualifying)-[:BY_DRIVER]->(d:Driver),(q)-[:FOR_RACE]->(r:Race) WHERE d.driverId=$driver AND r.year >= $lo AND r.year <= $hi RETURN d.forename+" "+d.surname AS Driver,count(CASE WHEN q.position=1 THEN 1 END) AS Poles'),
'fastest_pit': (['race'], r'\b(?:pit[ -]?stops?|pit[ -]lane (?:time|duration)|quickest stop)\b', ['fastest pit stop in race','minimum pit lane stop time'], 'MATCH (p:PitStop)-[:FOR_RACE]->(r:Race),(p)-[:BY_DRIVER]->(d:Driver) WHERE r.raceId=$race AND p.milliseconds > 0 WITH min(p.milliseconds) AS minimum,collect({driver:d.forename+" "+d.surname,stop:p.stop,ms:p.milliseconds}) AS stops UNWIND stops AS stop WITH stop,minimum WHERE stop.ms=minimum RETURN stop.driver AS Driver,stop.stop AS Stop,stop.ms AS Milliseconds,stop.ms/1000.0 AS Seconds ORDER BY Milliseconds,Driver,Stop'),
'season_leader': (['years'], r'\b(?:points leader|season leader|champion|led (?:the )?(?:standings|championship)|topped|(?:most|highest)\s+(?:(?:world championship|championship|grand prix|race|total)\s+)*points(?: total)?)\b', ['season points leader','driver with highest grand prix points'], 'MATCH (x:Result)-[:BY_DRIVER]->(d:Driver),(x)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season) WHERE ($lo IS NULL OR s.year >= $lo) AND ($hi IS NULL OR s.year <= $hi) WITH s,d,sum(x.points) AS Points WITH s,max(Points) AS highest,collect({driver:d.forename+" "+d.surname,points:Points,id:d.driverId}) AS standings UNWIND standings AS driver WITH s,driver,highest WHERE driver.points=highest RETURN s.year AS Year,driver.driver AS Driver,driver.points AS Points,false AS Includes_Sprint_Points ORDER BY Year,Driver,driver.id'),
'prediction': (['driver','race'],r'\b(?:predict\w*|forecast\w*|chance|probability|will|likely|odds)\b.*\b(?:podium|top[ -](?:three|3))\b|\b(?:podium|top[ -](?:three|3))\b.*\b(?:prediction|forecast|chance|probability|odds)\b',['predict a driver podium','chance of future podium'],None),
'out_of_scope': ([],r'\b(?:weather|salary|football|recipes?|stocks?|tickets?|net worth|tyre pressure|tire pressure|telemetry|capital|cook|music)\b',['football scores','weather forecast','driver salary','race ticket price'],None)
}
LABELS=list(SPECS)
_, _, _pole_examples, _pole_query = SPECS['pole_positions']
SPECS['pole_positions'] = (
    ['driver'], r'\bpoles?\b|\bqualified (?:first|1st)\b', _pole_examples,
    _pole_query.replace('r.year >= $lo AND r.year <= $hi',
                        '($lo IS NULL OR r.year >= $lo) AND ($hi IS NULL OR r.year <= $hi)')
               .replace('AS Poles', 'AS Poles,count(q) AS Qualifying_Entries'),
)
OPTIONAL_YEARS = {'driver_points', 'driver_podiums', 'circuit_wins', 'pole_positions',
                  'constructor_reliability', 'head_to_head'}
REVISION = 'backend-stabilization-v2.1'
YEAR = r'\b(?:19|20)\d{2}\b'
SECRET = re.compile(
    r'\b(?:gsk_[a-z0-9_-]{12,}|sk-(?:or-v1-)?[a-z0-9_-]{16,}|'
    r'(?:gh[pousr]_|github_pat_)[a-z0-9_]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16})\b'
    r'|\b(?:api[_ -]?key|password|access[_ -]?token|authorization)\s*[:=]\s*(?:Bearer\s+)?\S+', re.I,
)
FOLLOW = re.compile(r'^(?:and|what about|how about)\b', re.I)
CAREER = re.compile(r'\b(?:career(?:[ -]wide)?|all[ -]time|ever|all (?:recorded )?(?:years|seasons|history)|overall)\b', re.I)
SAME_PERIOD = re.compile(r'\b(?:that|(?:the )?same) (?:year|season|period|range)\b', re.I)
METRIC = {
    'driver_points': 'Grand Prix result points only, excluding sprint points.',
    'driver_podiums': 'Grand Prix result positions 1–3. Entries counts matching recorded participation.',
    'circuit_wins': 'Grand Prix result position 1. Entries counts matching recorded participation.',
    'constructor_reliability': 'Classified entries divided by entries with a recorded status. The percentage is entry-level, not a share of distinct races.',
    'head_to_head': 'Only teammate races with a shared constructor qualify. Lower positive positionOrder is ahead. Ties have neither driver ahead. Races with missing valid order or multiple shared constructors are counted separately and excluded from ahead counts.',
    'pole_positions': 'First place in Qualifying records, which may differ from the starting grid.',
    'fastest_pit': 'Positive recorded pit lane durations, which need not represent stationary tyre-changing time. All tied minimums are shown.',
    'season_leader': 'Grand Prix result points per season, excluding sprint points. All joint leaders are shown.',
}
ORDER=['out_of_scope','prediction','head_to_head','constructor_reliability','fastest_pit','pole_positions','circuit_location','season_leader','race_podium','circuit_wins','driver_podiums','driver_points']
def rule(text):
    if re.search(SPECS['out_of_scope'][1], text, re.I):
        return 'out_of_scope'
    if re.search(SPECS['prediction'][1], text, re.I) or re.search(
        r"^\s*(?:predict|forecast)\s+[\w .’'-]+\s+(?:at|in)\s+.+\b(?:grand prix|gp)\b", text, re.I,
    ):
        return 'prediction'
    if re.search(r'\b(?:predict\w*|forecast\w*|will)\b', text, re.I):
        return 'out_of_scope'
    if re.search(r'\b(?:how many|how often|count|number of)\b', text, re.I) and re.search(SPECS['driver_podiums'][1], text, re.I):
        return 'driver_podiums'
    if re.search(r'\b(?:first|second|third|1st|2nd|3rd)\s*(?:,|and|&)\s*(?:first|second|third|1st|2nd|3rd)\b', text, re.I):
        return 'race_podium'
    if re.search(r'\b(?:how many|how often|count|number of)\b', text, re.I) and re.search(SPECS['circuit_wins'][1], text, re.I):
        return 'circuit_wins'
    for label in ORDER[2:]:
        if re.search(SPECS[label][1], text, re.I):
            return label
    return None

def fold(s): return ''.join(c for c in unicodedata.normalize('NFKD',str(s).casefold()) if not unicodedata.combining(c))
def norm(s): return re.sub(r'[^a-z0-9]','',fold(s))
def alias_matches(text, alias):
    words = re.findall(r'\w+', fold(alias)) if alias else []
    if not words:
        return iter(())
    return re.finditer(r"(?<!\w)" + r"[\s_\-–—’']*".join(map(re.escape, words)) + r"(?!\w)", text)


def contains(text, alias):
    return next(alias_matches(fold(text), alias), None) is not None


def redact_secrets(text):
    return SECRET.sub('[redacted credential]', text)


def parse_period(text):
    years = list(re.finditer(YEAR, text))
    if not years:
        return None
    first, last = int(years[0][0]), int(years[-1][0])
    if len(years) == 2:
        connector = text[years[0].end():years[1].start()].strip().lower()
        between = re.search(r'\bbetween\s*$', text[:years[0].start()], re.I)
        if connector in ('-', '–', '—', 'to', 'through', 'until') or (between and connector == 'and'):
            return min(first, last), max(first, last)
    if len(years) > 1:
        raise ValueError('Specify one year or an inclusive range, such as 2019 to 2021.')
    prefix = text[:years[0].start()]
    for word, bounds in (
        ('before', (None, first - 1)), ('after', (first + 1, None)),
        ('since', (first, None)), ('until', (None, first)), ('through', (None, first)),
    ):
        if re.search(rf'\b{word}\s*$', prefix, re.I):
            return bounds
    return first, first


def podium_positions(text):
    if re.search(r'\b(?:(?:full|complete) podium|top[ -](?:three|3))\b', text, re.I):
        return [1, 2, 3]
    patterns = (
        r'\b(?:first|1st|winner|who won|won)\b',
        r'\b(?:second|2nd|runner[ -]up)\b',
        r'\b(?:third|3rd)\b',
    )
    positions = [i for i, pattern in enumerate(patterns, 1) if re.search(pattern, text, re.I)]
    return positions or ([1, 2, 3] if re.search(r'\bpodium\b', text, re.I) else [])

class Neural:
    def __init__(self,minimum=.35,margin=.04):
        from sentence_transformers import SentenceTransformer
        import numpy as np
        self.np=np; self.model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); self.minimum=minimum; self.margin=margin
        self.examples=[(k,s) for k,v in SPECS.items() for s in v[2]]
        self.vec=self.model.encode([s for k,s in self.examples],normalize_embeddings=True)
    def classify(self,text):
        scores=self.vec @ self.model.encode(text,normalize_embeddings=True)
        ranked=sorted([(max(float(scores[i]) for i,(k,_) in enumerate(self.examples) if k==label),label) for label in LABELS],reverse=True)
        if ranked[0][0]<self.minimum or ranked[0][0]-ranked[1][0]<self.margin: return None
        return ranked[0][1]

    def classify_hybrid(self, text):
        """Require rule agreement before a similarity prediction refuses a request."""
        label = self.classify(text)
        return None if label == 'out_of_scope' and rule(text) != label else label

CATALOG={
'driver':'MATCH (n:Driver) RETURN n.driverId AS id,n.forename+" "+n.surname AS name,[n.surname,n.driverRef,n.code] AS aliases',
'constructor':'MATCH (n:Constructor) RETURN n.constructorId AS id,n.constructor_name AS name,[n.constructorRef] AS aliases',
'circuit':'MATCH (n:Circuit) RETURN n.circuitId AS id,n.circuit_name AS name,[n.circuitRef,n.circuit_loc] AS aliases',
'race':'MATCH (n:Race) RETURN n.raceId AS id,n.name AS name,n.year AS year,[] AS aliases'}
EXTRA={'redbull':['Red Bull'],'mercedesamg':['Mercedes'],'silverstone':['Silverstone Circuit'],'monza':['Autodromo Nazionale di Monza']}


def entity_candidates(text, kind, rows):
    folded = fold(text)
    candidates = []
    for row in rows:
        aliases = [row['name'], *(row.get('aliases') or ())]
        if kind == 'race':
            aliases.append(re.sub(r'\s+Grand Prix$', ' GP', row['name'], flags=re.I))
        aliases.extend(alias for alias, names in EXTRA.items() if row['name'] in names)
        for alias in filter(None, aliases):
            if norm(alias) in {'f1', 'gp', 'team', 'race', 'circuit', 'track', 'driver',
                              'and', 'the', 'for', 'not', 'who', 'how', 'was', 'did', 'win'}:
                continue
            for match in alias_matches(folded, alias):
                start, end = match.span()
                if (
                    len(norm(alias)) <= 3
                    and kind != 'circuit'
                    and not text[start:end].isupper()
                ):
                    continue
                candidates.append((start, end, norm(alias) == norm(row['name']), row))
    return candidates


def select_entities(candidates):
    """Resolve nonoverlapping mentions, keeping tied candidates for clarification."""
    mentions = []
    for start, end, full, row in sorted(candidates, key=lambda item: (not item[2], item[0]-item[1], item[0])):
        if any(start < right and end > left for left, right, _ in mentions):
            continue
        options = {candidate['id']: candidate for left, right, exact, candidate in candidates
                   if (left, right, exact) == (start, end, full)}
        mentions.append((start, end, options))
    return sorted(mentions)


def omitted_entity(text, kind):
    """Only inherit an entity when the wording leaves that slot implicit."""
    patterns = {
        'driver': r'\b(?:he|she|they|his|her|their|same driver)\b',
        'constructor': r'\b(?:same (?:team|constructor)|that team|their team)\b',
        'circuit': r'\b(?:there|same (?:track|circuit)|that (?:track|circuit))\b',
        'race': r'\b(?:there|(?:same|that) (?:race|grand prix))\b',
    }
    return bool(re.search(patterns[kind], text, re.I))


class Graph:
    def __init__(self,path='config.txt'):
        from neo4j import GraphDatabase
        cfg=dict(tuple(v.strip() for v in line.split('=',1)) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if '=' in line and not line.lstrip().startswith('#'))
        self.driver=GraphDatabase.driver(cfg['URI'],auth=(cfg['USERNAME'],cfg['PASSWORD'])); self.database=cfg.get('DATABASE') or None; self.driver.verify_connectivity()
    def run(self,q,p=None):
        with self.driver.session(database=self.database) as s: return [r.data() for r in s.run(q,p or {})]
    def catalog(self): return {k:self.run(q) for k,q in CATALOG.items()}
    def close(self): self.driver.close()
@dataclass
class Session:
    graph: object
    classifier: object=rule
    cache: dict=field(default_factory=dict)
    intent: str=None
    def __post_init__(self):
        self.catalog=self.graph.catalog()
        self.pending=None
        self.by_id={k:{r['id']:r for r in rows} for k,rows in self.catalog.items()}
    def handle(self,text):
        text = text.strip()
        classify = getattr(self.classifier, 'classify', self.classifier)
        mode = (
            'rule' if classify is rule else
            'neural' if getattr(classify, '__func__', None) is Neural.classify else
            'hybrid' if getattr(classify, '__func__', None) is Neural.classify_hybrid else 'custom'
        )
        diagnostics = {'revision': REVISION, 'classifier_mode': mode}

        def respond(status, message=None, **values):
            diagnostics.update(retrieval_status=status, row_count=len(values.get('rows', ())))
            logging.info('F1 retrieval %s', diagnostics)
            return dict(values, status=status, message=message, cache=dict(self.cache), diagnostics=diagnostics)

        def clarify(message, reason, missing=()):
            diagnostics.update(clarification_reason=reason, missing_parameters=list(missing))
            return respond('clarify', message)

        if SECRET.search(text):
            return clarify('Do not enter credentials in chat. Use the API configuration sidebar.', 'credential_detected')
        if not text or text.count('?') > 1:
            return clarify('Please submit one Formula 1 question at a time.', 'invalid_question_count')
        predicted = classify(text)
        diagnostics['predicted_intent'] = predicted
        if predicted == 'out_of_scope':
            return respond('out_of_scope', 'The knowledge graph cannot answer this question.')
        try:
            explicit_period = parse_period(text)
        except ValueError as error:
            return clarify(str(error), 'unsupported_year_list')

        position_followup = (
            self.intent == 'race_podium'
            and re.fullmatch(r'(?:who (?:finished|came|placed) )?(?:first|second|third|runner[ -]up)\s*\??', text, re.I)
        )
        follow = bool(FOLLOW.search(text) or SAME_PERIOD.search(text) or position_followup
                      or (CAREER.search(text) and predicted is None)
                      or any(omitted_entity(text, kind) for kind in ('driver', 'circuit', 'constructor', 'race')))
        if predicted is None and self.pending and not position_followup:
            label, prior = self.pending
            pending_reply = True
        else:
            label = predicted or (self.intent if follow else None)
            pending_reply = False
            prior = self.cache if follow else {}
        if label not in SPECS:
            return clarify('Please rephrase your Formula 1 question.', 'unrecognized_intent')
        slots, _, _, query = SPECS[label]
        positions = None
        if label == 'race_podium':
            positions = podium_positions(text) or prior.get('positions') or [1, 2, 3]
        relevant = [kind for kind in slots if kind not in ('years', 'driver2')]
        if label == 'head_to_head':
            relevant.append('constructor')

        if explicit_period is not None:
            period = explicit_period
        elif not CAREER.search(text):
            period = prior.get('lo'), prior.get('hi')
        else:
            period = None, None
        lo, hi = period
        found = {}
        matched_spans = []
        race_name_mentioned = False
        for kind in relevant:
            if kind == 'driver' and label == 'head_to_head':
                limit = 2
            else:
                limit = 1
            candidates = entity_candidates(text, kind, self.catalog[kind])
            if kind == 'race':
                race_name_mentioned = bool(candidates)
                race_lo, race_hi = period
                if period == (None, None) and prior.get('race'):
                    race_lo = race_hi = self.by_id['race'][prior['race']]['year']
                candidates = [item for item in candidates
                              if (race_lo is None or item[3]['year'] >= race_lo)
                              and (race_hi is None or item[3]['year'] <= race_hi)]
                if race_name_mentioned and not candidates:
                    return clarify('No matching Grand Prix in that period.', 'race_period_mismatch', ('race',))
            mentions = select_entities(candidates)
            matched_spans.extend((start, end) for start, end, _ in mentions)
            ids = []
            for _, _, options in mentions:
                if len(options) > 1:
                    names = sorted({f"{row['name']} {row['year']}" if kind == 'race' else row['name']
                                    for row in options.values()})
                    # Keep the supplied entities and ask for the missing race year.
                    if kind == 'race' and len({row['name'] for row in options.values()}) == 1:
                        pending = {key: value for key, value in found.items() if key in slots}
                        pending['race_options'] = tuple(options)
                        if positions:
                            pending['positions'] = positions
                        self.pending = label, pending
                    if kind != 'race':
                        pending = dict(found)
                        if period != (None, None):
                            pending.update(lo=lo, hi=hi)
                        if positions:
                            pending['positions'] = positions
                        self.pending = label, pending
                    return clarify(f"Which {kind}? " + ', '.join(names), 'ambiguous_entity', (kind,))
                identifier = next(iter(options))
                if identifier not in ids:
                    ids.append(identifier)
            if len(ids) > limit:
                return clarify(f'Specify {limit} unambiguous {kind} entities.', 'multiple_entities', (kind,))
            if ids:
                found[kind] = ids[0]
            if len(ids) == 2:
                found['driver2'] = ids[1]

        year_fragment = re.sub(YEAR, '', FOLLOW.sub('', text)).strip(' ?!.,-')
        if (pending_reply and 'race_options' in prior and not race_name_mentioned and explicit_period
                and re.fullmatch(r'(?:in|for|the|season|\s)*', year_fragment, re.I)):
            options = [self.by_id['race'][identifier] for identifier in prior['race_options']]
            matching = [row for row in options if (lo is None or row['year'] >= lo) and (hi is None or row['year'] <= hi)]
            if len(matching) != 1:
                return clarify('Specify a year with one matching Grand Prix.', 'ambiguous_race_year', ('race',))
            found['race'] = matching[0]['id']

        fragment = list(fold(text))
        for start, end in matched_spans:
            fragment[start:end] = ' ' * (end - start)
        fragment = FOLLOW.sub('', ''.join(fragment))
        unrecognized_text = fragment
        fragment = re.sub(YEAR, '', fragment)
        fragment = CAREER.sub('', SAME_PERIOD.sub('', fragment))
        fragment = re.sub(r'\b(?:in|at|for|before|after|since|until|through|from|between|to|and|the|overall|please|instead|whole|entire|his|her|their)\b', '', fragment, flags=re.I)
        metric_only = FOLLOW.search(text) and re.fullmatch(r'\s*(?:points|podiums?|poles?|wins?)\s*[?!.,]*', fragment, re.I)
        elliptical = bool(position_followup or metric_only) or not re.search(r'\w', fragment)
        if follow and predicted is None and not pending_reply and not elliptical:
            return clarify('Specify the Formula 1 question and any new entity by name.', 'unknown_followup_entity')

        inherited = {}
        for kind in relevant:
            if kind not in found and kind in prior and (pending_reply and elliptical or follow and (elliptical or omitted_entity(text, kind))):
                inherited[kind] = prior[kind]
        if label == 'head_to_head' and 'driver' not in found and 'driver2' in prior and (pending_reply or elliptical):
            inherited['driver2'] = prior['driver2']
        if label == 'head_to_head' and pending_reply and 'driver' in found and 'driver2' not in found and 'driver' in prior:
            found['driver2'] = found['driver']
            found['driver'] = prior['driver']
        found = {**inherited, **found}
        if 'race' in inherited and explicit_period:
            old_race = self.by_id['race'][inherited['race']]
            races = [row for row in self.catalog['race'] if row['name'] == old_race['name']
                     and (lo is None or row['year'] >= lo) and (hi is None or row['year'] <= hi)]
            if len(races) != 1:
                return clarify('Specify a year with one matching Grand Prix.', 'ambiguous_race_year', ('race',))
            found['race'] = races[0]['id']
        if label == 'head_to_head':
            if 'driver2' in found and found.get('driver') == found['driver2']:
                found.pop('driver2')
            constructor_text = SAME_PERIOD.sub('', unrecognized_text)
            if ('constructor' not in found and 'constructor' not in inherited
                    and re.search(r'\b(?:at|for|with)\s+(?!(?:before|after|since|until)\b)[a-z]', constructor_text, re.I)):
                return clarify('Specify a known constructor or omit the constructor filter.', 'unknown_constructor', ('constructor',))

        cache = dict(found)
        if positions:
            cache['positions'] = positions
        temporal = label in OPTIONAL_YEARS or 'years' in slots
        if temporal and period != (None, None):
            cache.update(lo=lo, hi=hi)
        missing = [slot for slot in slots if slot != 'years' and slot not in found]
        if 'years' in slots and (lo is None or hi is None):
            missing.append('years')
        if missing:
            if pending_reply and 'race_options' in prior:
                cache['race_options'] = prior['race_options']
            self.pending = label, cache
            return clarify('Please specify ' + ', '.join(missing) + '.', 'missing_parameters', missing)

        params = dict(found)
        if temporal:
            params.update(lo=lo, hi=hi)
        if label == 'head_to_head':
            params.setdefault('constructor', None)
        resolved = {key: self.by_id['driver' if key == 'driver2' else key][identifier]['name']
                    for key, identifier in found.items()}
        if temporal:
            resolved['history_scope'] = 'specific_period' if period != (None, None) else 'all_recorded_history'
            if period != (None, None):
                resolved.update(year_from=lo, year_to=hi)
        if 'race' in found:
            race_year = self.by_id['race'][found['race']]['year']
            cache.update(lo=race_year, hi=race_year)
            resolved['year'] = self.by_id['race'][found['race']]['year']
        result = {'intent': label, 'entities': params, 'resolved_entities': resolved}
        if label in METRIC:
            result['metric_definition'] = METRIC[label]
        diagnostics.update(query_id=label if query else None, resolved_entities=resolved,
                           temporal_scope=resolved.get('history_scope', resolved.get('year')),
                           inherited_parameters=sorted(inherited),
                           inherited_period=bool(explicit_period is None and period != (None, None)))

        if label == 'prediction':
            self.cache, self.intent, self.pending = cache, label, None
            return respond('prediction', 'Open prediction view.', **result)
        try:
            rows = self.graph.run(query, params)
        except Exception:
            diagnostics['error_category'] = 'graph_query_failed'
            return respond('error', 'Graph retrieval failed.', **result)

        if label == 'race_podium':
            rows = sorted(rows, key=lambda row: (row['Position'], row['Driver']))
            result.update(raw_rows=rows, requested_positions=positions)
            rows = [row for row in rows if row['Position'] in positions]
        if label == 'head_to_head' and rows:
            fields = ('Shared_Races', 'Compared_Races', 'Driver_Ahead', 'Other_Ahead',
                      'Ties', 'Missing_Finishing_Order', 'Ambiguous_Shared_Constructor')
            result['totals'] = {key: sum(row[key] for row in rows) for key in fields}
        self.cache, self.intent, self.pending = cache, label, None
        message = None if rows else 'The knowledge graph has no matching records for that question.'
        return respond('ok' if rows else 'empty', message, cypher=query, rows=rows, **result)
