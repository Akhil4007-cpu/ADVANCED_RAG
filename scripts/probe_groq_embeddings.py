from dotenv import load_dotenv
import os, groq, sys
load_dotenv()
client = groq.Groq(api_key=os.getenv('GROQ_API_KEY'))
models = client.models.list()
print('CHECK_START')
for m in models.data:
    mid = getattr(m,'id',None)
    name = getattr(m,'name',None)
    if not mid:
        continue
    if getattr(m,'input_modalities',[]) and 'text' not in m.input_modalities:
        continue
    try:
        resp = client.embeddings.create(input=['hello world'], model=mid)
        if hasattr(resp,'data') and len(resp.data)>0:
            print(f"OK:{mid}:{name}")
            sys.exit(0)
        else:
            print(f"NO_DATA:{mid}:{name}")
    except Exception as e:
        print(f"NO:{mid}:{name}:{e}")
print('CHECK_DONE')
sys.exit(2)
