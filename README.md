# Uzun bağlamda dil modeli değerlendirmesi

Bu bitirme projesi, uzun belgelerde soru yanıtlarken iki davranışı ayrı ölçüyor. Model yeterli kanıt varken yanıttan kaçınabilir. Kanıt yoksa metnin desteklemediği bir cevap verebilir. Deney, aynı soruları 4K, 8K ve 16K bağlamlarda farklı kanıt konumlarıyla karşılaştırıyor.

## Depo yapısı

| Klasör | İçerik |
| --- | --- |
| `src/` | Veri hazırlığı, bağlam üretimi, yerel model çalıştırma ve kör etiketleme |
| `data/` | İlk üç Natural Questions soru kartı, sabit Qwen tokenizer’ı ve lisans metni |
| `archive/` | İlk sentetik denemeler, tek soruluk Wikipedia testi ve 42 girdilik denemenin verileri |
| `results/` | Paylaşılan pilot ölçümleri ve veri hazırlığı özetleri |
| `local/` | Yerel veri, çalışma kayıtları, etiketler, model ağırlıkları ve çalıştırıcılar |

## Sonuçlar

- Qwen 7B, Wikipedia pilotunda **224 girdiyi kesilmeden** işledi. [Çalıştırma özeti](results/qwen7b_wikipedia_pilot/summary.json)
- Ana örneklemdeki 80 sorudan **72’si**, 2023 Wikipedia snapshot’ının ilk parçasıyla otomatik kurallara takılmadan en az 17.000 çeldirici tokenına ulaştı. Kalan sekiz havuz ve dolaylı ipucu incelemesi bekliyor. [Ana veri taraması](results/main80_screen_summary.json)
- NarrativeQA aktarım setinde **20 soru ve 5 farklı belge** var. Bağlam metinleri iki modelin tokenizer’ında 16K sınırına sığıyor. [Aktarım seti özeti](results/narrativeqa_transfer/summary.json)
- İlk teknik denemelerin ölçümleri de erişilebilir. [42 girdilik sentetik pilot](results/qwen7b_pilot42/summary.json)

## Yerel kullanım

Komutları depo kökünden Python 3.12 ile çalıştır.

```powershell
python -m pip install -r requirements.txt
```

### Wikipedia pilotu ve model testleri

| Betik | Görevi |
| --- | --- |
| [build_pilot10_cards.py](src/build_pilot10_cards.py) | Kaydedilmiş Natural Questions doğrulama yanıtlarından 10 pilot kartı ve ana örneklem dışlama listesi oluşturur. İlk üç kart `data/` altındadır. |
| [collect_pilot10_passages.py](src/collect_pilot10_passages.py) | Wikipedia kaynaklarını toplar ve soru bazında cevap sızıntısı taraması yapar. |
| [build_pilot10_contexts.py](src/build_pilot10_contexts.py) | 140 bağlamı ve P1–P3 istem eşleşmelerini üretir. |
| [run_pilot10_qwen.py](src/run_pilot10_qwen.py) | Teklifteki koşullarla Qwen’in 224 pilot girdisini çalıştırır. |
| [benchmark_pilot_models.py](src/benchmark_pilot_models.py) | `mistral` veya `phi` seçimiyle kısa ve 16K donanım testi yapar. Modelin dosya özetini ve kesilme durumunu kontrol eder. |
| [review_app.py](src/review_app.py) | Sızıntı incelemesini ve kör etiketlemeyi yerel tarayıcıda açar. |

Yerel üretim için llama.cpp ve ilgili GGUF ağırlıkları gerekir. Betikler yerel dosyaları `local/llama/` ve `local/models/` altında arar. İnceleme arayüzü, hazırlanmış bağlamları ve model yanıtlarını `local/wikipedia_pilot10/` altından okur. Etiketleri `local/review/labels.sqlite` dosyasına yazar.

```powershell
python src/review_app.py --open
python src/review_app.py --export local/review/labels.csv
```

### Ana veri ve aktarım seti

- [select_main80.py](src/select_main80.py), Natural Questions doğrulama verisinden 80 soru seçer ve pilot soru kimliklerini, satırları ve kaynak sayfalarını dışlar. Yerel Parquet için `--first-validation-shard` kullanılır.
- [screen_main80_offline.py](src/screen_main80_offline.py), yerel 2023 Wikipedia Parquet dosyalarında ilgili makaleleri arar, otomatik sızıntı taraması yapar ve havuzların token sayılarını kaydeder. [screen_main80.py](src/screen_main80.py) çevrimiçi aramayı ve ortak tarama kurallarını içerir.
- [build_transfer20.py](src/build_transfer20.py), LongBench arşivini ve Mistral tokenizer’ını `local/data_inputs/` altından okur. İncelenmiş NarrativeQA çiftlerini `local/transfer20/narrativeqa20.jsonl` dosyasına yazar.

### İlk denemeler

[build_contexts.py](archive/build_contexts.py), arşivdeki 42 sentetik bağlamı ve CSV manifestini yeniden üretir. [run_qwen_smoke.py](archive/run_qwen_smoke.py), ilk Qwen denemesinin komut satırı girişidir. [run_rontgen_wikipedia_pilot.py](archive/run_rontgen_wikipedia_pilot.py), ilk gerçek Wikipedia denemesini tek soruda yeniden üretmek için kullanılır.

Kaynak bağlantıları, sabitlenmiş sürümler ve lisanslar [kaynak notlarında](SOURCES_AND_LICENSES.md) yer alıyor.
