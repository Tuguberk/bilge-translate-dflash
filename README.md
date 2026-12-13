# Bilge-gemma3-27b-translate için DFlash drafter: eğitim ve ölçüm kodu

Bu depo, [Tuguberk/Tuguberk-Bilge-gemma3-27b-translate-DFlash](https://huggingface.co/Tuguberk/Tuguberk-Bilge-gemma3-27b-translate-DFlash) drafter modelini üretmek ve ölçmek için kullanılan kodun tamamını içerir. Drafter, TÜBİTAK BİLGEM'in [Bilge-gemma3-27b-translate](https://huggingface.co/BILGEM-AI/Bilge-gemma3-27b-translate) çeviri modelini spekülatif kod çözmeyle hızlandırır. Hızlanma tek istekte 2,15–2,8 kat (BF16), FP8 ile birlikte 3,9–5,0 kattır. Çıktılar kayıpsızdır.

Kodun yaptıkları:

- Eğitim verisini hedef modelin kendi çevirileriyle üretir.
- Hedef modelin ara katman çıktılarını (hidden states) çıkarır.
- [speculators](https://github.com/vllm-project/speculators) ile DFlash drafter'ı eğitir.
- Hızı, kabul oranını, çeviri kalitesini (BLEU, chrF, COMET-22, M-ETA) ve kayıpsızlığı vLLM ve llama.cpp üzerinde ölçer.

İlgili yayınlar:

| | |
|---|---|
| Drafter (vLLM + llama.cpp GGUF) | [Tuguberk/Tuguberk-Bilge-gemma3-27b-translate-DFlash](https://huggingface.co/Tuguberk/Tuguberk-Bilge-gemma3-27b-translate-DFlash) |
| Hedef model Q8_0 GGUF | [Tuguberk/Tuguberk-Bilge-gemma3-27b-translate-Q8_0-GGUF](https://huggingface.co/Tuguberk/Tuguberk-Bilge-gemma3-27b-translate-Q8_0-GGUF) |
| Eğitim verisi (79.944 EN→TR çift) | [Tuguberk/Tuguberk-EN-TR-Translation-Distill-Bilge-gemma3-27b-80k](https://huggingface.co/datasets/Tuguberk/Tuguberk-EN-TR-Translation-Distill-Bilge-gemma3-27b-80k) |
| llama.cpp için Gemma 3 desteği | [ggml-org/llama.cpp#34589](https://github.com/ggml-org/llama.cpp/pull/34589), fork: [Tuguberk/llama.cpp@gemma3-layer-inp](https://github.com/Tuguberk/llama.cpp/tree/gemma3-layer-inp) |

Ayrıntılı sonuçlar ve yöntem drafter'ın model kartındadır.

## Ortam

Tüm işler tek bir NVIDIA GB10 (ASUS Ascent GX10, 128 GB birleşik bellek, aarch64) üzerinde, Docker içinde çalıştırıldı. Betikler bu kurulumun yollarını kullanır; başka bir makinede yolları değiştirmeniz gerekir.

| Container içi yol | Anlamı |
|---|---|
| `/w` | Çalışma dizini: bu deponun içeriği ve `out/`, `kalite/` çıktıları |
| `/models/BILGEM-AI/Bilge-gemma3-27b-translate` | Hedef modelin yerel kopyası |
| `/tok` | Hugging Face token dosyası (salt okunur bağlanır; yalnızca kapılı veri setlerini indirmek için) |

**İmajlar** (`docker/`):

1. **`Dockerfile`:** `vllm/vllm-openai:cu135-nightly-aarch64` üzerine speculators kurar. Kullanılan speculators commit'i `6dca1b351bd08ee0aba220cc4d40eb477af4ff6d`; kaynak, `speculators/` klasörü olarak imaja kopyalanır.
2. **`Dockerfile.g3`:** `gemma3_eagle.py` ile vLLM'in Gemma 3 sınıflarına EAGLE-3/DFlash arayüzünü (`SupportsEagle3`, ara katman çıktıları) ekler. Bu yama olmadan vLLM, Gemma 3 hedef modelden hidden state veremez.
3. **`Dockerfile.wandb`:** Eğitim kaydı için wandb ekler.

```bash
docker build -t gx10-speculators:prova -f docker/Dockerfile .      # speculators/ klasörü yanında olmalı
docker build -t gx10-speculators:gemma3 -f docker/Dockerfile.g3 docker/
docker build -t gx10-speculators:wandb -f docker/Dockerfile.wandb docker/
```

## Akış

### 1. Veri, hidden state, eğitim ve ölçüm (`tg/bilge.sh`)

Tek betik, uçtan uca ve kaldığı yerden devam edebilir. Her adım bitince `$O/.adim-<ad>` işareti bırakır.

1. **Çeviri verisi** (`tg/veri2.py`): Beş kaynaktan İngilizce metin seçer: Vikipedi, Simple Wikipedia, TriviaQA, OASST1, GSM8K. Paylar kaynak token sayısına göre ayarlanır. EA-MT ve hız testleriyle örtüşen metinler elenir. Ardından hedef model vLLM'de greedy çeviri yapar. Hedef metin modelin kendi çıktısıdır.
2. **Hidden state çıkarma:**
   - `speculators prepare-data` ve `generate-offline-data` çalışır; hedef katmanlar 2, 31 ve 59'dur.
   - `tg/dogrula.py`, çıkarılan son katmanın model çıktısıyla tutarlı olduğunu kontrol eder.
3. **Eğitim:** `speculators train --speculator-type dflash`. Ayarlar: 3 katman, blok 8, taslak sözlük 32k, 512 ankor.
4. **Ölçüm** (`tg/olc.py`): Hedef model tek başına ve DFlash ile çalıştırılır. Üç test seti kullanılır: 60 Vikipedi paragrafı, 100 EA-MT cümlesi ve 20 çok turlu sohbet. Tek istek ve 16 eşzamanlı istekte hız, kabul oranı ve birebir aynı çıktı sayısı ölçülür.

```bash
# ilk 40k ornek, 3 epoch
N=40000 O=/w/out/bilge40k EPOCH=3 RUN=bilge27b-dflash-40k bash /w/tg/bilge.sh
```

### 2. 80k'ya devam (`tg/bilge80k.sh`)

1. Birinci turun metinleri hariç tutularak farklı tohumla 40k yeni veri üretilir ve hidden state'leri çıkarılır.
2. `tg/birlestir.py`, iki veri dizinini yeniden çıkarma yapmadan birleştirir. Hidden state'ler sembolik bağlantıyla bağlanır ve token tutarlılığı doğrulanır.
3. 40k drafter'dan 2 epoch devam eğitimi yapılır (`LR=3e-4`).
4. Her iki epoch'un checkpoint'i ölçülür. Yayınlanan model 1. epoch'tur; doğrulama kaybı en düşük olan odur.

### 3. K taraması ve FP8 (`tg/hizfp8.sh`)

- `num_speculative_tokens` 3–7 arasında taranır. K=7 seçildi.
- FP8 hedef (vLLM anında nicemleme) DFlash'lı ve DFlash'sız ölçülür.

### 4. Kalite testi (`kalite/`)

- **`kur.sh`:** Ayrı bir venv kurar ve COMET-22, WMT18, FLORES+ devtest ve EA-MT-1375'i indirir. `yama.py` ve `yama2.py`, unbabel-comet'i Python 3.14 ve transformers 5 ile çalışır hale getirir.
- **`kalite.sh`:** Her kurulum için vLLM sunucusu açar, `uret.py` ile 5.387 cümleyi greedy çevirir ve sonda `skor.py` çalıştırır.
- **`skor.py`:** BLEU, chrF, COMET-22 ve EA-MT için M-ETA (varlık adı doğruluğu) hesaplar. Kurulum çiftleri arasında birebir aynı çıktı oranını ve farklı çıkan cümlelerdeki COMET farkını da raporlar.

### 5. llama.cpp / GGUF (`gguf/`)

- **`drafter_hf.py`:** speculators çıktısını llama.cpp dönüştürücüsüne uygun hale getirir (`DSparkSpeculator`, `is_causal: true`). Ardından `convert_hf_to_gguf.py ... --target-model-dir` çalıştırılır.
- **`gguf-zincir.sh` ve `olc_llama.py`:** `llama-server` ile Q8_0 hedef modeli DFlash'lı ve DFlash'sız ölçer. Hız, kabul oranı ve `uret.py` ile kalite hesaplanır.
- **Gemma 3 desteği:** Gemma 3 hedef modelle DFlash için llama.cpp'de tek satırlık bir değişiklik gerekir; yukarıdaki PR'a veya fork'a bakın.

### 6. Yayın (`yayin/`)

- `yukle.py` ve `yukle-gguf.py`: Hugging Face'e yükleme.
- `dogrula.sh`: Drafter'ın HF'ten vLLM ile yüklenip çalıştığını kontrol eder.
- `veriseti.py`: Eğitim verisini parquet'e dönüştürür.

## vLLM ile DFlash kullanırken dikkat edilecekler

- `--max-num-batched-tokens 4096` verin. 2048 sınırında blok-16 drafter'ın ısınma adımı RoPE taşmasıyla çöküyordu.
- Paylaşılan cihazda vLLM'e her zaman `--gpu-memory-utilization` verin.

## Lisans

Bu depodaki kod Apache-2.0 lisanslıdır.

Kodun ürettiği modeller ve veriler ayrı koşullara tabidir:

- Drafter ve GGUF dosyaları: Gemma Terms of Use ve TÜBİTAK Bilge Additional Terms. Ayrıntılar ilgili model kartlarındadır.
- Veri seti: CC BY-SA 4.0.

Bu bağımsız bir çalışmadır; TÜBİTAK, TÜBİTAK BİLGEM veya Google tarafından onaylanmamış ya da desteklenmemiştir. Built with Bilge: https://bilge.gov.tr/license

## Teşekkür

Bu araştırma için laboratuvar imkânı sağlayan [Doç. Dr. Yasin KÜTÜK](https://www.yasinkutuk.com)'e teşekkür ederim.
