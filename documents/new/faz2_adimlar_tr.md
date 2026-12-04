# Faz 2: Minik Adımlar

> Ayrıntılı plan ve gerekçeler: [`faz2_tr.md`](faz2_tr.md). Bu belge o planı **küçük, tek başına kontrol edilebilen adımlara** bölüyor ve entegrasyon sonrası koda göre güncelliyor (`SIM_CONTRACT` v2, gözlem 909, `src.*` yolları).
> **Hedef (Faz 2 kapısı):** 1v0 `ctf_pillars`'ta GRU modeliyle ≥%90 başarı ve viewer'da eğitilmiş ajanı izlemek.

## Nasıl çalışıyoruz

- Her adımı **sen yazıyorsun**. Takıldığında ya da bitirdiğinde "X adımı" diye sor: açıklama, yakın-son kod (sohbette) ve kod incelemesi benden.
- Bir adım bitmeden sonrakine geçme. Her adımın bir **Kontrol** satırı var: test ya da çalıştırılacak bir komut. O geçmeden adım bitmiş sayılmaz.
- Her adımdan sonra `uv run pytest` hep yeşil kalmalı.
- **Commit:** her adımdan sonra küçük bir commit önerilir (en geç her alt aşamanın sonunda). Mesajlar İngilizce, örneğin `feat(config): add TrainConfig and train.yaml`.
- **Branch:** `main`'den `faz2` gibi bir feature branch aç, alt aşamalar bittikçe PR (E1, E2). `SIM_CONTRACT` değişirse iki kişinin onayı gerekir (E3).
- Bir adım ~30–90 dakikalık iş olacak şekilde bölündü. Büyük gelirse sor, daha da bölelim.

## İlerleme

| Alt aşama | Adımlar |
| :--- | :--- |
| 0 · Entegrasyonu doğrula | [ ] 0.1 · [ ] 0.2 · [ ] 0.3 · [ ] 0.4 |
| 2.1 · Deney config'leri | [ ] 2.1.1 · [ ] 2.1.2 · [ ] 2.1.3 · [ ] 2.1.4 · [ ] 2.1.5 |
| 2.2 · Env eklemeleri | [ ] 2.2.1 · [ ] 2.2.2 · [ ] 2.2.3 · [ ] 2.2.4 · [ ] 2.2.5 · [ ] 2.2.6 |
| 2.3 · Ağ + dağılım | [ ] 2.3.1 · [ ] 2.3.2 |
| 2.4 · PPO | [ ] 2.4.1 · [ ] 2.4.2 · [ ] 2.4.3 · [ ] 2.4.4 · [ ] 2.4.5 · [ ] 2.4.6 · [ ] 2.4.7 · [ ] 2.4.8 |
| 2.5 · Log + checkpoint | [ ] 2.5.1 · [ ] 2.5.2 · [ ] 2.5.3 · [ ] 2.5.4 · [ ] 2.5.5 · [ ] 2.5.6 |
| 2.6 · İlk eğitim (MLP) | [ ] 2.6.1 · [ ] 2.6.2 · [ ] 2.6.3 · [ ] 2.6.4 |
| 2.7 · 1D-CNN + GRU | [ ] 2.7.1 · [ ] 2.7.2 · [ ] 2.7.3 · [ ] 2.7.4 · [ ] 2.7.5 |
| 2.8 · AI izleme | [ ] 2.8.1 · [ ] 2.8.2 · [ ] 2.8.3 |

---

## 0 · Entegrasyonu Ubuntu'da doğrula

Eğitimden önce simülasyonun GPU'da doğru ve hızlı çalıştığından emin oluyoruz. Komutlar: [`../komutlar_tr.md`](../komutlar_tr.md).

### 0.1 Kurulum ve testler
- **Yap:** `git switch main && git pull` (PR birleştiyse), `uv sync`, `uv run pytest`.
- **Kontrol:** 92 test geçiyor, `test_jax_gpu` dahil.

### 0.2 Viewer'da elle kontrol
- **Yap:** `uv run python scripts/play.py` ve `--mode random --laser` ile oyna. [`../oyun_kurallari_tr.md`](../oyun_kurallari_tr.md)'deki kurallara bakarak sırayla dene: bayrak al → üsse getir (sayı) → kendi bayrağın yerdeyken dokun (geri döner) → lazerle vur (bayrak düşer, ajan 2.5 s sonra kendi spawn'ında doğar) → kamera (C, sağ tık, tekerlek).
- **Kontrol:** Hepsi kurallardaki gibi davranıyor. Farklı bir şey görürsen not al, birlikte bakalım.

### 0.3 SPS ölçümü
- **Yap:** `komutlar_tr.md` §5'teki kodu lazer kapalı ve açık çalıştır, `num_envs` = 1024 / 4096 / 8192 dene.
- **Kontrol:** Sayılar `memory.md`'ye yazıldı. Eğitimde kullanılacak `num_envs` için bir başlangıç fikrimiz var.

### 0.4 Faz 2 branch'i
- **Yap:** `git switch -c faz2` (`main`'den).
- **Kontrol:** `git status -sb` → `## faz2`.

---

## 2.1 · Deney config'leri

**Neden:** 1v0 deneyi temel config'ten farklı ayarlar istiyor (1 ajan, rakip yok, kısa bölüm). İleride onlarca deney olacak. Her deney için sadece farkları yazacağız.

### 2.1.1 `configs/train.yaml` ve `TrainConfig`
- **Yap:** `faz2_tr.md` §2.1'deki `ppo`, `model`, `log` bölümleriyle `configs/train.yaml`. `src/configs/schema.py`'ye `PPOConfig`, `ModelConfig`, `LogConfig`, `TrainConfig` ekle, `Configs`'e `train: TrainConfig` alanı ekle.
- **Bilgi:** `load_all` `Configs`'teki her alan için `<alan>.yaml` dosyasını okuyor, yani yeni dosya otomatik yüklenir.
- **Dikkat:** YAML'da `3.0e-4` yaz (`3e-4` string olur). `Configs` hashable kalmalı (`test_hashable`), çünkü config `jit`'e statik olarak gidiyor. Bu yüzden config'te liste kullanma.
- **Kontrol:** `test_real_configs_load`'a `train` alanlarını kontrol eden satırlar ve yanlış tip testi (örneğin `lr: "fast"` → hata).

### 2.1.2 `deep_merge(base, override)`
- **Yap:** `src/configs/loader.py`'de iki dict'i iç içe birleştiren saf bir fonksiyon. Dict'ler özyinelemeli birleşir, diğer her şey (sayı, string, liste) override'daki değerle **değiştirilir**.
- **Neden ayrı adım:** Birleştirme mantığını doğrulamadan önce yükleme ile karıştırmamak için.
- **Kontrol:** Testler: iç içe tek alan değişiyor, kardeş alanlar korunuyor; `base` değişmiyor (kopya); liste birleşmiyor, değiştiriliyor.

### 2.1.3 `load_all(config_dir, experiment=None)`
- **Yap:** Önce bütün YAML'ları ham dict olarak oku, `experiment` verildiyse `configs/experiments/<ad>.yaml`'ı `deep_merge` ile üstüne yaz, **en son** `_build` ile katı doğrula.
- **Neden doğrulama en sonda:** Override'daki yanlış yazılmış bir anahtar da aynı katı kurala takılsın ve hata mesajında tam yol yazsın.
- **Kontrol:** Testler: override bir alanı değiştiriyor, diğerleri temel değerinde kalıyor; override'da bilinmeyen anahtar → `ConfigError` (yolu içeriyor); olmayan deney adı → anlaşılır hata.

### 2.1.4 `to_dict(cfg)`
- **Yap:** `Configs` → iç içe dict (`dataclasses.asdict`).
- **Neden:** Eğitimde kullanılan config'in tamamı checkpoint'e ve run klasörüne yazılacak (2.5).
- **Kontrol:** `to_dict` → YAML'a yaz → `_build` ile geri yükle → ilk nesneye eşit.

### 2.1.5 İlk deney dosyası
- **Yap:** `configs/experiments/f2_1v0_mlp.yaml`: `team_size: 1`, `max_steps: 600` (60 s), `score_limit: 1`, `model.kind: mlp`. `opponents` alanı 2.2.1'de gelecek, şimdilik ekleme.
- **Kontrol:** `load_all("configs", experiment="f2_1v0_mlp")` çalışıyor (test).

---

## 2.2 · Env eklemeleri

**Neden:** Env'i rakipsiz 1v0 görevi ve eğitim log'ları için hazırlamak. Gözlem ve aksiyon düzeni **değişmiyor**, `SIM_CONTRACT` v2 kalıyor.

### 2.2.1 `episode.opponents: active | none`
- **Yap:** Şemaya `opponents: str` ekle, env'de geçerli değerleri kontrol et (`active`/`none` dışı → `ConfigError`). `none` iken `reset`'te mavi ajanlar `alive = False` başlasın.
- **⚠ Tuzak (koddan):** `src/sim/laser.py` → `respawn()` ölü ve sayacı 0 olan her ajanı diriltir. Lazer açıkken `opponents: none` verilirse mavi ajan ilk tick'te dirilir. Ya iki ayarın birlikte kullanılmasını `ConfigError` ile yasakla ya da respawn'u sadece "oyundaki" ajanlara uygula. İkincisi Faz 3'e daha uygun.
- **Kontrol:** Testler: `opponents: none` ile 200 rastgele adımda mavi hep ölü (lazer kapalı **ve** açık); kırmızının ışınlarında hiç `enemy` yok. `f2_1v0_mlp.yaml`'a `opponents: none` ekle.

### 2.2.2 Kullanılmayan ödül alanlarını temizle
- **Yap:** `rewards.exploration_weight` ve `rewards.cell_size_m`'yi şemadan ve YAML'dan kaldır.
- **Neden:** Katı loader'ın amacı, kodun kullanmadığı bir ayarın sessizce taşınmaması.
- **Kontrol:** Testler yeşil; `environment.yaml`'da bu iki satır kalmadı.

### 2.2.3 Progress shaping (potential-based)
- **Yap:** `rewards.progress_weight` ekle. Env'de `Φ(s) = −mesafe(ajan, hedef) / harita_köşegeni`. Hedef: bayrak taşımıyorsa rakip bayrak, taşıyorsa kendi üssü. Ödüle `progress_weight · (γ·Φ(s′) − Φ(s))` eklenir. γ, `train.ppo.gamma`'dan okunur (env bütün `Configs`'i biliyor).
- **Dikkat:**
  - Hedefi **adımın başındaki** duruma göre seç ve aynı hedefle hem Φ(s) hem Φ(s′)'yi hesapla. Yoksa bayrak alındığı an Φ sıçrar.
  - Φ(s′)'yi **auto-reset'ten önceki** durumdan hesapla (ödül zaten orada hesaplanıyor).
  - Ölü/pasif ajanlar için shaping 0.
- **Kontrol:** Testler: bayrağa doğru yürüyen pozitif, uzaklaşan negatif alıyor; `γ = 1` ile bir bölüm boyunca toplam ≈ `progress_weight · (Φ_son − Φ_ilk)` (teleskop); `progress_weight: 0` iken ödül eskisiyle aynı.

### 2.2.4 Karar: süre dolunca bootstrap (sadece anlama + not)
- **Konu:** Süre gözlemde yok, bu yüzden süre dolması (`truncated`) gerçek bir son değil. Doğrusu, son durumun değeriyle bootstrap yapmak. Ama auto-reset yüzünden son gözlem dönmüyor (`SIM_CONTRACT` → "Note for training").
- **Seçenekler:** (A) `done = terminated | truncated` say: basit, hafif yanlı, JaxMARL de böyle yapıyor. (B) `info`'ya auto-reset öncesi gözlemi ekle: doğru, ama ışın hesabı iki kez yapılır.
- **Öneri:** 1v0'da önce **(A)**. Bölümlerin çoğu sayıyla bitmeye başlayınca etkisi küçülür. Value kaybında tuhaflık görürsek (B)'ye geçeriz.
- **Kontrol:** Kararı `faz2_tr.md`'ye ve `memory.md`'ye bir satırla yaz.

### 2.2.5 `LogWrapper`
- **Yap:** `src/envs/wrappers.py`. Env'i saran bir sınıf: state'e `episode_return`, `episode_length` (ajan başına) ekler. Bölüm bitince bunları `returned_episode_return/length`'e kopyalayıp sıfırlar. `info`'ya `success` ekler (1v0'da: bölüm `terminated` ile, yani sayıyla bitti).
- **Neden:** Eğitim metrikleri (ortalama getiri, başarı oranı) buradan okunacak. Env'in kendisi sade kalır.
- **Kontrol:** `tests/test_wrappers.py`: elle kurulmuş 3 adımlık bölümde `returned_episode_return` doğru; sayıyla biten bölümde `success = True`, süre dolarak bitende `False`; `jit(vmap)` ile çalışıyor.

### 2.2.6 Viewer'da deney config'i
- **Yap:** `scripts/play.py`'ye `--exp <ad>` ekle (`load_all(..., experiment=...)`).
- **Kontrol:** `uv run python scripts/play.py --exp f2_1v0_mlp` → tek kırmızı ajan, mavi yok (ölü olarak çiziliyorsa sorun değil), sayı yapınca maç bitip yeniden başlıyor.

---

## 2.3 · Ağ + dağılım

### 2.3.1 `MultiCategorical`
- **Yap:** `src/models/distributions.py`. Logit'ler `(…, 11)` gelir, `action_dims = (3, 3, 3, 2)`'ye göre 4 kola bölünür. `sample(key) → (…, 4)`, `log_prob(a)` = kolların toplamı, `entropy()` = kolların toplamı. `jax.nn.log_softmax` ile elle, `distrax` yok.
- **Kontrol:** `tests/test_models.py`: `log_prob(sample())` = elle hesaplanan kol log-olasılıklarının toplamı; örnekler her kolda geçerli aralıkta; uniform logit'lerde entropi = `3·log 3 + log 2 ≈ 3.989`.

### 2.3.2 MLP `ActorCritic`
- **Yap:** `src/models/mlp.py` (flax.linen). Actor ve critic için ayrı gövdeler: `909 → 256 → 256 → 11` ve `909 → 256 → 256 → 1`. `tanh` aktivasyon, orthogonal başlangıç, actor'ün son katmanında `scale = 0.01`.
- **Neden 0.01:** Başlangıç politikası neredeyse uniform olur, ajan her aksiyonu dener.
- **Kontrol:** Shape testi `(B, 909) → logits (B, 11), value (B,)`; başlangıçta entropi ≈ 3.989.

---

## 2.4 · PPO (MLP)

**Yapı:** `faz2_tr.md` §2.4'teki ağaç. Parçaları tek tek yazıp her birini test ediyoruz, en sonda birleştiriyoruz.

### 2.4.1 Oyuncak env
- **Yap:** `src/envs/toy.py`: 1 boyutta hedefe git. Gözlem `[konum, hedef]`, aksiyon sol/sağ, hedefe varınca ödül ve `terminated`. Arayüz `CTFEnv` ile **aynı**: `reset(key)`, `step(key, state, actions) → obs, state, reward, terminated, truncated, info`, `num_agents`, `obs_size`, `action_dims`.
- **Neden:** Trainer'daki işaret, eksen ve maske hatalarını CTF'nin karmaşıklığından ayırmak. Bu görev birkaç saniyede öğrenilmeli.
- **Kontrol:** Testler: hedefe giden aksiyonlar `terminated` ve pozitif ödül veriyor; `jit(vmap)` çalışıyor.

### 2.4.2 `Transition` ve rollout
- **Yap:** `src/training/ppo.py`'de `Transition(obs, action, log_prob, value, reward, done, valid)` ve `num_steps` boyunca `lax.scan` ile `vmap(env.step)` çalıştıran rollout. Ajan ekseni düzleştirilir: `B = num_envs · N`.
- **Kontrol:** Oyuncak env'de shape testi: her alan `(T, B, …)`; son gözlem `(B, obs_size)`.

### 2.4.3 GAE bağlantısı
- **Yap:** `last_value = critic(last_obs)`, `done` = env'in `terminated | truncated`'ı (2.2.4-A) ajanlara yayılmış hali, `compute_gae(...)`.
- **Bilgi:** Bizim env'de `done_t`, `t` adımında dönen gözlemin **yeni bölüme** ait olduğunu söyler. `compute_gae` da `done_t` ile `V(s_{t+1})` bootstrap'ını kesiyor, yani ikisi uyumlu.
- **Kontrol:** Oyuncak env'de bölüm sınırında avantajın sonraki bölüme sızmadığı test (`test_gae.py::test_done_blocks_leak`'in rollout'lu hali).

### 2.4.4 PPO kaybı
- **Yap:** `ppo_loss(params, batch)`: clip'li actor kaybı, clip'li value kaybı, entropi, minibatch içinde avantaj normalizasyonu. `valid` maskesiyle **maskeli ortalama** (1v0'daki pasif mavi ajan kayba girmez).
- **Kontrol:** Testler: `valid = False` olan satırları değiştirmek kaybı ve gradyanı değiştirmiyor; parametreler değişmemişken `ratio = 1` ve `clip_frac = 0`.

### 2.4.5 Güncelleme adımı
- **Yap:** `update_epochs × num_minibatches` döngüsü (`lax.scan`), minibatch'ler karıştırılarak bölünür. `optax.chain(clip_by_global_norm, adam)`, `anneal_lr` ile lineer azalan öğrenme hızı.
- **Kontrol:** Oyuncak env'de bir güncelleme çalışıyor, metrikler sonlu.

### 2.4.6 `make_train`
- **Yap:** `make_train(cfg, env) → (init_runner(key), train_chunk(runner))`. `train_chunk` `jit`'li ve `log.updates_per_chunk` güncelleme yapıyor. `RunnerState = (train_state, env_state, last_obs, key)`. Metrikler: getiri, başarı oranı, bölüm uzunluğu, kayıplar, entropi, `clip_frac`, `approx_kl`.
- **Neden chunk:** Chunk'lar arasında Python log ve checkpoint yazabilsin (2.5).
- **Kontrol:** Aynı key ile iki kez → birebir aynı parametreler (determinizm).

### 2.4.7 Oyuncak görevde öğrenme
- **Kontrol:** Test: eğitimden sonra ortalama getiri belirgin şekilde artıyor ve başarı oranı yüksek. **Bu geçmeden CTF'ye geçme.**

### 2.4.8 CTF smoke testi
- **Yap:** `f2_1v0_mlp` config'i ve küçük ayarla (`num_envs = 8`, `num_steps = 16`, 2 güncelleme) `CTFEnv` üzerinde `train_chunk`.
- **Kontrol:** Test: çalışıyor, metrikler sonlu, pasif mavi ajanın `valid`'i hep `False`.

---

## 2.5 · Log + checkpoint

### 2.5.1 Bağımlılık kararı
- **Yap:** `tensorboardX` + `tensorboard` için karar ver (`faz2_tr.md` önerisi). Onaylarsan `uv add tensorboardX tensorboard`, `pyproject.toml` ve `uv.lock`'u commit'le.
- **Kontrol:** `uv run python -c "import tensorboardX"`.

### 2.5.2 Run klasörü
- **Yap:** `runs/<tarih>_<deney>/` aç, içine `config.yaml` (`to_dict` çıktısı) yaz. `runs/`'u `.gitignore`'a ekle.
- **Kontrol:** Test (`tmp_path` ile): klasör ve `config.yaml` oluşuyor, `config.yaml` geri yüklenince aynı `Configs`.

### 2.5.3 TensorBoard
- **Yap:** Her chunk'tan sonra metrikleri ve SPS'i yaz. x ekseni = env adımı (`update × num_envs × num_steps`).
- **Kontrol:** Kısa bir çalıştırmadan sonra `uv run tensorboard --logdir runs/` ile eğriler görünüyor.

### 2.5.4 Checkpoint kaydet/yükle
- **Yap:** `src/training/checkpoint.py` (`flax.serialization`): parametreler, optimizer durumu, güncelleme sayısı, env adımı, RNG anahtarı, config dict, `git rev-parse HEAD`, `SIM_CONTRACT` sürümü. Sürüm için kodda tek bir sabit tut (örneğin `SIM_CONTRACT_VERSION = "v2"`).
- **Kontrol:** Testler: kaydet → yükle → parametreler birebir aynı; farklı sürümle yükleme → hata.

### 2.5.5 Devam etme (`--resume`)
- **Kontrol:** Test: 4 chunk kesintisiz eğitim = "2 chunk + kaydet + yükle + 2 chunk" (birebir aynı parametreler). Env state'in de checkpoint'e girmesi ya da yeniden başlatılması gerekebilir; hangisini seçtiğini testte belli et.

### 2.5.6 `scripts/train.py`
- **Yap:** `--exp`, `--seed`, `--resume <run>`. Döngü: chunk → log → checkpoint.
- **Kontrol:** `uv run python scripts/train.py --exp f2_1v0_mlp` birkaç chunk çalışıp checkpoint yazıyor, `--resume` ile kaldığı yerden devam ediyor. `komutlar_tr.md` §6'yı gerçek komutlarla güncelle.

---

## 2.6 · İlk eğitim: 1v0 MLP

### 2.6.1 Deney defteri
- **Yap:** `documents/notes/faz2_deneyler.md`: her deney için config adı, adım sayısı, son başarı oranı, süre, gözlem.

### 2.6.2 Sadece seyrek ödül
- **Yap:** `ctf_open`, `progress_weight: 0`. Öğreniyor mu bak.
- **Dikkat:** Duvar cezası (−0.02/adım) açık. Ajan duvardan kaçmayı bayrağa gitmekten önce öğrenebilir. Tuhaflık görürsen bu deneyde `collision_penalty: 0.0` dene ve not et.

### 2.6.3 Progress shaping ile
- **Yap:** `progress_weight`'i açıp karşılaştır. Her değişiklik ayrı bir deney dosyası.

### 2.6.4 Hedefe kadar ayar
- **Yap:** `ctf_open`'da ≥%90 olunca `ctf_pillars`. Takılırsan `faz2_tr.md` §2.6'daki "takılırsan bakılacaklar" listesine bak. Ajanın ne yaptığını görmek için 2.8.1'i öne alabilirsin.
- **Kontrol:** İki haritanın sonuçları deney defterinde.

---

## 2.7 · 1D-CNN + GRU

### 2.7.1 `ScannedRNN`
- **Yap:** `src/models/rnn.py`: GRU zaman ekseninde `nn.scan` ile, `done` olunca gizli durum sıfırlanıyor.
- **Kontrol:** Testler: `done` sonrası çıktı = sıfırdan başlatılmış GRU'nun çıktısı; `nn.scan` ile T adım = adım adım T çağrı.

### 2.7.2 Kodlayıcı
- **Yap:** Gözlemi böl: ışınlar `(90, 10)` → `Conv1D(32, k=5) → Conv1D(32, k=5) → flatten`; öz-durum `(9)` → `Dense(64)`. Birleştir → `Dense(256)` → GRU(256) → actor/critic başlıkları.
- **Kontrol:** Shape testleri; 909'luk gözlemin doğru bölündüğünü gösteren test (ışın kısmı `[:900]`, öz-durum `[900:]`).

### 2.7.3 Recurrent rollout
- **Yap:** Gizli durum rollout carry'sinde taşınır, rollout başındaki durum (`init_hstate`) saklanır, sıfırlama `done`'a göre yapılır. `model.kind` ile MLP/GRU yolu seçilir.
- **Kontrol:** MLP yolu eski testlerden aynen geçiyor; GRU yolunda rollout shape testleri.

### 2.7.4 Recurrent güncelleme
- **Yap:** Minibatch'ler **env (aktör) ekseninde** bölünür, zaman ekseninde değil. Her dizi `init_hstate`'ten başlayarak yeniden işlenir.
- **Kontrol:** Oyuncak env'de GRU ile öğrenme testi; determinizm testi.

### 2.7.5 Kapı eğitimi
- **Yap:** `configs/experiments/f2_1v0_gru.yaml`, `ctf_pillars` 1v0.
- **Kontrol:** **≥%90 başarı**, deney defterinde.

---

## 2.8 · AI izleme modu

### 2.8.1 Politika yükleme
- **Yap:** `scripts/play.py --policy runs/<run>/ckpt --exp <ad>`: checkpoint'i yükle, bütün ajanlar politikayla oynasın. `--greedy` ile en olası aksiyon.
- **Kontrol:** Eğitilmiş MLP ajanı viewer'da bayrağı alıp üsse getiriyor.

### 2.8.2 GRU durumu
- **Yap:** GRU modelinde gizli durum viewer döngüsünde taşınır ve maç sonunda sıfırlanır.
- **Kontrol:** GRU ajanı viewer'da oynuyor.

### 2.8.3 HUD ve insan müdahalesi
- **Yap:** HUD'a seçili ajanın `V(s)` değeri ve aksiyon olasılıkları. `Tab` ile seçilen ajanı klavyeyle ele alma.
- **Kontrol:** `komutlar_tr.md` §7'yi gerçek komutlarla güncelle. **Faz 2 kapısı** (`faz2_tr.md` sonundaki liste) işaretlendi.
