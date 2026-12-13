p = "/w/kalite/venv/lib/python3.14/site-packages/comet/encoders/xlmr.py"
s = open(p).read()
eski = """        last_hidden_states, _, all_layers = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=False,
        )"""
yeni = """        # transformers 5: return_dict=False demetinden None alanlar (pooler) dusuyor; adla oku
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        last_hidden_states, all_layers = out.last_hidden_state, out.hidden_states"""
if eski in s:
    open(p, "w").write(s.replace(eski, yeni)); print("YAMA2 UYGULANDI")
else:
    print("zaten yamali" if "out.last_hidden_state" in s else "SATIR BULUNAMADI")
