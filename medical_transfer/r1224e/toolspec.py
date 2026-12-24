import json
NAMES=('abnormality_types','polyp_count','instrument_count','instrument_types','procedure_type','polyp_type','finding_count','finding_visibility')
FALLBACK='general_visual_agent'
def prompt(q,questions):
    tools=dict(zip(NAMES,questions));tools[FALLBACK]='Other requests, including those that cannot be answered by any exact specialist capability.'
    return ('Select exactly one tool whose output answers the user request. Different wording is allowed. '
            'Use general_visual_agent when none matches the requested information. Do not answer the question. '
            'All tools take empty arguments. Return only a single JSON object: {"tool":"registered_name","arguments":{}}.\n'
            'Available tools and their supported questions:\n'+json.dumps(tools)+'\nUser request:\n'+q)
def validate(raw):
    try:
        d=json.loads(raw)
        if isinstance(d,dict) and set(d)=={'tool','arguments'} and d['arguments']=={} and d['tool'] in (*NAMES,FALLBACK):
            return d['tool']
    except (ValueError,TypeError):
        pass
    return None
