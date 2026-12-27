# RedMagic 11 ko Automix Server banao (Phone Server Guide)

Mayank, tumhara RedMagic 11 (Snapdragon 8 Elite Gen 5, 12-24 GB RAM,
7500 mAh, liquid cooling) Render free (512 MB RAM, 0.1 CPU) aur Oracle
free (12 GB) dono se zyada taakatwar hai. Ye guide usi phone par Beatify
automix server chalane ke liye hai — bilkul muft, koi card nahi.

**Ek sach pehle:** server ka bada model (Beat This! final0) chalane wala
software `onnxruntime` seedha Termux (Android) ke liye banta hi nahi hai —
uske sirf Linux wale packet milte hain. Isliye hum phone ke andar ek chhota
sa Ubuntu (proot) chalakar usme server chalayenge. Ye tareeka aam hai aur
bina root ke kaam karta hai, lekin **tumhare phone par abhi test nahi hua
hai** — pehli baar me koi step atke to screenshot bhej dena.

---

## Step 1: Termux install karo (F-Droid se, Play Store se NAHI)

1. Phone ke browser me **f-droid.org** kholo, F-Droid app install karo.
2. F-Droid me **Termux** search karke install karo.
3. Saath me F-Droid se **Termux:Boot** bhi install kar lo (Step 8 ke liye).
4. Play Store wala Termux purana hai, use mat lena. Dono jagah se mix bhi
   mat karna.

## Step 2: Phone ki settings (server band na ho iske liye)

1. **Settings → Apps → Termux → Battery → Unrestricted** (battery
   optimization band). Termux:Boot ke liye bhi yahi karo.
2. **Charge limit on karo:** Settings me battery protection / charge limit
   (80% ya 90%) wala option on kar do. Phone hamesha charger par rahega,
   isse battery phoolne ka khatra kam hota hai.
3. Phone ko hamesha **charger + ghar ke Wi-Fi** se joda rakho. Liquid
   cooling hai, phir bhi phone ko band jagah / takiye ke neeche mat rakho,
   hawa lagti rahe.

## Step 3: Termux me zaroori cheezein install karo

Termux kholo aur ye commands ek-ek karke chalao (internet lagega,
pehli baar 5-15 minute lag sakte hain):

```bash
pkg update && pkg upgrade -y
pkg install -y git ffmpeg cloudflared proot-distro termux-api
termux-wake-lock
```

- `termux-wake-lock` phone ko sone se rokta hai taaki server chalta rahe.
  Upar notification me "wake lock" dikhega, ye sahi hai.

## Step 4: Ubuntu (proot) lagao — model yahi chalega

```bash
proot-distro install ubuntu
proot-distro login ubuntu
```

Ab tum Ubuntu ke andar ho. Wahan ye chalao:

```bash
apt update && apt install -y python3 python3-pip git ffmpeg curl
git clone https://github.com/unitymayank/beatify-automix-server.git
cd beatify-automix-server
pip install --break-system-packages numpy onnxruntime
sh fetch_model.sh
```

- `fetch_model.sh` bada model (83 MB) download karke uski jaanch
  (SHA-256) bhi kar dega. "OK" dikhna chahiye.
- **Unverified note:** `onnxruntime` ka Linux ARM64 packet Ubuntu-proot me
  chalna chahiye, lekin RedMagic 11 par ye abhi test nahi hua. Agar pip
  error de, to error ka screenshot bhej dena — dusra tareeka nikaalenge
  (jaise model bina wala halka mode, jo server me pehle se hai).

## Step 5: Server chalao

Ubuntu ke andar, repo wale folder me:

```bash
PORT=7860 python3 app.py
```

"automix-server on :7860" dikhe to server chal gaya. Dusri Termux
session (screen left se swipe karke "New session") me check karo:

```bash
curl http://127.0.0.1:7860/health
```

`{"ok": true, ... "beat_this_model": true}` aana chahiye.

## Step 6: Bahar se pahuchne ke liye Cloudflare Tunnel (muft)

Ghar ke bahar (mobile data) se app ko server tak pahuchna hai, iske liye
ek muft https link chahiye. Nayi Termux session me:

```bash
cloudflared tunnel --url http://127.0.0.1:7860
```

Screen par ek link aayega, jaise
`https://kuch-shabd-kuch-shabd.trycloudflare.com` — **yahi tumhara
server link hai.**

- **Dhyaan:** ye link har baar tunnel restart hone par **badal jata hai**.
  Phone restart ho ya tunnel band ho, to naya link app me dobara daalna
  hoga. Hamesha ke liye ek hi link chahiye to Cloudflare ka muft account
  + apna domain lagega (named tunnel) — wo baad me kar sakte hain.
- **Ye link kisi ko mat bhejo.** Jiske paas link hoga wo tumhare phone
  se analysis karwa sakta hai. Server me rate limit pehle se hai
  (20 request/minute), phir bhi link private rakho.

## Step 7: Beatify app me link daalo

1. Beatify kholo → **Settings → Automix → Server automix analysis** on karo.
2. Server URL wali jagah par Step 6 wala `https://...trycloudflare.com`
   link daalo (Render wala purana link hata kar).
3. **Test server connection** dabao — "answering" aana chahiye.
4. Ek download kiya hua gaana chalao, automix on karke suno.

Ghar par hi ho to tunnel ki zaroorat nahi — app me seedha
`http://<phone-ka-Wi-Fi-IP>:7860` bhi chal sakta hai, lekin app https
maangta hai, isliye tunnel wala link hi sabse aasan hai.

## Step 8: Phone restart ho to server apne aap chale (Termux:Boot)

1. Termux:Boot app ek baar khol lo (permission ke liye).
2. Termux me ye file banao:

```bash
mkdir -p ~/.termux/boot
cat > ~/.termux/boot/start-automix.sh << 'EOF'
#!/data/data/com.termux/files/usr/bin/sh
termux-wake-lock
proot-distro login ubuntu -- bash -c "cd ~/beatify-automix-server && PORT=7860 nohup python3 app.py > ~/server.log 2>&1 &"
sleep 5
nohup cloudflared tunnel --url http://127.0.0.1:7860 > ~/tunnel.log 2>&1 &
EOF
chmod +x ~/.termux/boot/start-automix.sh
```

3. Restart ke baad naya tunnel link `~/tunnel.log` me milega:
   `grep trycloudflare ~/tunnel.log` — wo link app me dobara daalna hoga
   (quick tunnel ka link badalta hai, Step 6 wala note dekho).

## Roz ka istemal / dikkat aaye to

- Server band karna ho: jis session me chal raha hai wahan `Ctrl+C`.
- Phone garam ho raha ho to charge limit aur hawa ka dhyaan rakho;
  analysis ke time thoda garam hona aam hai.
- App "server unreachable" bole to pehle phone par dekho: Termux chal
  raha hai? Wi-Fi juda hai? Tunnel wala link badal to nahi gaya?
- Render wala server backup ke roop me rehne do — phone band ho to app
  me Render ka link daal kar kaam chal jayega.

---

## Aage ke bade model (is phone par mumkin hai)

Render par jo model RAM ki wajah se nahi chal sakte the, wo is phone par
chal sakte hain. Ye **andaaze (guesses)** hain, test ke baad hi pakka hoga:

| Model / feature | Kya fayda | RAM andaaza | Time/gaana andaaza |
|---|---|---|---|
| **HTDemucs** (vocal stem alag karna) | Bol bilkul saaf pehchane jayenge, vocal clash andaze se nahi, asal vocal se hoga | ~1-2 GB | 20-60 second |
| **All-In-One** structure model | Intro/verse/chorus/bridge ke naam zyada sahi (Demucs stems par chalta hai) | ~1-2 GB (stems ke saath) | 10-30 second |
| Mel-Band RoFormer (sabse achha vocal) | HTDemucs se bhi saaf vocal, lekin model ~913 MB ka hai | ~2-4 GB | 1-3 minute, garam bhi zyada |
| Beat This! final0 (pehle se hai) | Beat/downbeat — pehle se sabse achha free model | ~300 MB | kuch second |

**Salah wala kram:** pehle HTDemucs jodo (vocal asal me alag hoga, automix
ka sabse bada farak yahi dega), phir All-In-One (hisson ke naam sahi
honge). SongFormer aur Essentia/madmom wale model license ki wajah se
nahi lagenge (non-commercial weights) — ye baat phone par bhi waisi hi
rahegi.

Cache ki wajah se har gaana sirf pehli baar time lega; dobara wahi gaana
turant jawab dega. Isliye 30-60 second ka pehla analysis chalega, kyunki
app agla gaana pehle se analyze karwa leta hai.
