# Long-context language model evaluation

Bu bitirme projesi, uzun belgelerden soru yanıtlarken iki davranışı ölçer. İlki, bağlamda yeterli kanıt varken modelin yanıt vermekten kaçınması. İkincisi, yeterli kanıt yokken modelin bağlamla desteklenmeyen bir yanıt vermesi.

## Round 1 altyapı denemesi

- `pilot_cards.json`, Natural Questions doğrulama kümesinden üç soru, kabul edilen cevap varyantları ve kaynak revizyonları içerir.
- `build_contexts.py`, aynı veri listesinden hem `smoke_contexts.jsonl` hem `smoke_manifest.csv` üretir. Soru başına 4K, 8K ve 16K bağlamların her birinde üç kanıt konumu ve bir kanıtsız girdi vardır. İki kısa kontrolle toplam 42 girdi elde edilir. Uzunluk, soru ve model biçimlendirmesi eklenmeden önceki bağlam metnine aittir.
- `results/` altında Qwen2.5-0.5B-Instruct ile ilk dört deneme ve [Qwen2.5-7B-Instruct ile 42 girdilik çalışma](results/qwen7b_pilot42/summary.json) bulunur. 7B Q4_K_M çalışması RTX 5070 üzerinde başlatma dahil 202,554 saniye sürdü. En yüksek örneklenen toplam GPU belleği 6.158 MiB, medyan istek süresi 3,643 saniyeydi. Sunucu 42 girdide kesilme bildirmedi.
- 7B çalışmasında kanıt bulunan 30 girdinin 29'unda cevap varyantı eşleşti. Bir yanıt 64 çıktı tokenı sınırına ulaştı. Kanıt bulunmayan 12 girdinin tamamında model `INSUFFICIENT_CONTEXT` işaretini verdi. Bunlar üç soru, tek istem ve tekrarlanan sentetik dolgu ile elde edilmiş otomatik etiketlerdir. Bağlamsal destek ve ana deney performansı ayrıca ölçülecek.

## Yerelde yeniden üretme

```powershell
python -m pip install -r requirements.txt
python build_contexts.py
python run_qwen_smoke.py --server local/llama/llama-server.exe --model local/models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf --contexts smoke_contexts.jsonl --output local/qwen7b_pilot42 --device Vulkan1 --all
python summarize_qwen_pilot.py
```

Q4_K_M ağırlıklarının iki parçasını aynı dizine yerleştir. Çalışmada llama.cpp b12844 ve Vulkan kullanıldı. `--device` değeri sisteme bağlıdır. Varsayılan çalışma ilk sorudaki dört koşulu kullanır. Model revizyonu ve girdi dosyasının SHA-256 özeti [çalışma kaydında](results/qwen7b_pilot42/run_metadata.json) yer alır.

## Wikipedia çeldirici adayları

`collect_wikipedia_candidates.py`, üç sorunun konularıyla ilişkili dokuz İngilizce Wikipedia makalesinin 1 Kasım 2023 veya öncesindeki son revizyonundan paragraflar alır. En az 20 kelimelik paragrafları normalleştirilmiş cevap varyantları ve kaynak kanıt pasajıyla tam metin örtüşmesi açısından tarar. [İlk tarama kaydında](results/wikipedia_candidate_screen.json) 237 paragraf ve 15 eleme vardır. Kalan 222 adayın dolaylı ipuçları açısından incelenmesi ve birleştirilen bağlamların tekrar taranması gerekir. Bu adaylar 42 girdilik çalışmada kullanılan sentetik bağlamlara eklenmedi.

```powershell
python collect_wikipedia_candidates.py --output local/wikipedia_pilot_candidates.json --summary results/wikipedia_candidate_screen.json
```

Veri, revizyon ve lisans ayrıntıları [kaynak notlarında](SOURCES_AND_LICENSES.md) yer alır.
