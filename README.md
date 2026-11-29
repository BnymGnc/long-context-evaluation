# L06 Round 1 pilot başlangıcı

pilot_cards.json: Natural Questions validation setinden üç soru. Her kartta veri kaydı, Wikipedia revizyonu, doğrulanmış kısa cevap ve kaynak kanıtı yer alır.
smoke_contexts.jsonl: Üç soru için 14'er girdi. İçerik, konum ve uzunluk kontrolleri içeren bir altyapı denemesidir. Geçici dolgu sentetiktir. Ana deney için seçilecek İngilizce Wikipedia çeldiricilerinin yerini tutmaz.
smoke_manifest.csv: Metinler olmadan koşulları ve ölçülen uzunlukları gösterir.
build_contexts.py ve tokenizer.json: Aynı 42 girdiyi tekrar oluşturur. Python'da tokenizers==0.22.2 kurulu olmalıdır. Paket açıldıktan sonra python build_contexts.py çalıştırılır.

Tamamlanan kontroller: 42 kayıt, hedefli 36 bağlamda 4096/8192/16384 token, 27 kanıtlı uzun bağlamda %10/%50/%90'a en fazla 0,5 yüzde puan sapma. Kanıtlı girdilerde onaylı cevap varyantları var, geçici kanıtsız girdilerde bu varyantlar bulunmadı. Bu kontrol, ana veri için dolaylı sızıntı incelemesi değildir. results/ klasöründe, Qwen2.5-0.5B-Instruct ile tek soruda yapılan dört gerçek denemenin ham çıktıları ve ayarları bulunur. Bu çalışma planlanan 7B deneyine hazırlıktır.

Veri kaynağı: Google Natural Questions, validation, satırlar 2, 17, 34. Kaynak pasajların revizyon bağlantıları kartlarda bulunur.
https://ai.google.com/research/NaturalQuestions/download
https://huggingface.co/datasets/google-research-datasets/natural_questions

Referans tokenizer: Qwen2.5-7B-Instruct, a09a35458c702b33eeacc393d103063234e8bc28.
https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28

Yerel model denemesi: run_qwen_smoke.py, llama.cpp sunucusunu yalnızca yerel bilgisayarda açar, ilk kart için dört koşulu çalıştırır, ham cevapları ve süreleri kaydeder. --help ile parametreler görülebilir. Varsayılan model bilgileri Qwen2.5-7B-Instruct-GGUF Q4_K_M sürümüne aittir. Farklı bir ağırlıkla altyapı denemesinde --model-repo ve --model-revision birlikte belirtilmelidir. Model dosyaları pilot arşivine dahil değildir.

## Bu klasörden çalışma

- Bağlamları yeniden üretmek için Python'da requirements.txt bağımlılığını kur ve python build_contexts.py komutunu çalıştır.
- Bilgisayara özgü model dosyası ve Vulkan çalıştırıcısı local/ altında durur. Bunlar ve yerel Python paketleri GitHub deposuna eklenmez.
- 0.5B ön denemesini tekrarlamak için PowerShell'de bu klasörde aşağıdaki komutu çalıştır. Yeni kayıtlar local/run-05b altında oluşur. Mevcut doğrulanmış kayıtlar results/ altında kalır.

```powershell
python run_qwen_smoke.py --server local/llama/llama-server.exe --model local/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --contexts smoke_contexts.jsonl --output local/run-05b --device Vulkan1 --model-repo Qwen/Qwen2.5-0.5B-Instruct-GGUF --model-revision 9217f5db79a29953eb74d5343926648285ec7e67
```

- Güncel teklif ve Round 1 PDF'leri docs/ klasöründe. Qwen 7B çalıştırması için tamamlanmış ağırlık dosyaları henüz bu klasörde yok.

Veri ve tokenizer icin kaynak ve lisans bilgileri: [SOURCES_AND_LICENSES.md](SOURCES_AND_LICENSES.md).
