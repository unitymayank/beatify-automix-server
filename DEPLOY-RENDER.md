# Beatify Automix Server — Render par free deploy (bina card)

Ye server Beatify app ke liye gaane analyze karta hai (beat, sections, vocal, key).
Render ke free plan par chalega. **Card nahi lagega, paisa nahi katega.**
Payment method bilkul mat jodna — bina payment method ke free limit khatam
hone par server ruk jata hai, bill nahi banta.

## Step 1: GitHub par naya repo banao
1. github.com par login karo (tumhara account: unitymayank).
2. Upar right me **+** dabao → **New repository**.
3. Naam rakho: `beatify-automix-server`
4. **Public** rakho (private bhi chalega, Render dono leta hai).
5. **Create repository** dabao. README/.gitignore wala tick mat lagana.

## Step 2: Files upload karo
1. `automix-server-render.zip` ko phone/computer par extract (unzip) karo.
2. GitHub repo page par **uploading an existing file** link dabao
   (ya **Add file → Upload files**).
3. Extract ki hui **saari files** select karke drag kar do:
   `app.py`, `analysis.py`, `song_structure.py`, `automix_analysis.py`,
   `Dockerfile`, `render.yaml`, `fetch_model.sh`, `requirements.txt`,
   `README.md`, `DEPLOY-RENDER.md`, `.dockerignore`, `.gitignore`
4. Neeche **Commit changes** dabao.

Dhyaan: files repo ke **root** me honi chahiye, kisi folder ke andar nahi.
`Dockerfile` root me dikhna chahiye.

## Step 3: Render par account banao (bina card)
1. render.com kholo → **Get Started** / **Sign Up**.
2. **GitHub se sign up** karo (sabse aasan, repo connect ho jayega).
3. Card maange to **skip** karo. Payment method bilkul mat jodo.

## Step 4: Server deploy karo
1. Render dashboard me **New +** → **Web Service**.
2. Apna repo `beatify-automix-server` chuno → **Connect**.
   (Repo na dikhe to **Configure account** se GitHub permission do.)
3. Settings aise rakho:
   - **Name:** `beatify-automix` (ya jo mann kare)
   - **Region:** Singapore
   - **Branch:** main
   - **Runtime / Language:** Docker
   - **Instance Type / Plan:** **Free** (ye sabse zaroori hai)
4. **Deploy Web Service** / **Create Web Service** dabao.
5. Pehli baar 5–10 minute lagenge (model download hota hai image banne me).
   Logs me `automix-server on :...` dikhe to server chal gaya.

`render.yaml` file repo me hai, isliye Render zyada settings khud bhar lega.
Phir bhi **Free plan** wala option apni aankh se confirm kar lena.

## Step 5: URL copy karke Beatify me daalo
1. Render page ke upar server ka URL milega, kuch aisa:
   `https://beatify-automix.onrender.com`
2. Browser me `https://beatify-automix.onrender.com/health` kholo.
   Jawab aaye to server zinda hai.
3. Beatify app kholo → **Settings → Automix → Server automix analysis**
   on karo, URL wahan paste kar do.

## Jaanna zaroori hai
- **Server sota hai:** 15 minute koi use na kare to free server so jata hai.
  Agli baar jaghne me lagbhag 1 minute lagega. Tab tak app phone wale
  model se kaam chala lega, gaana rukega nahi.
- **Pehla gaana slow hoga:** naya gaana analyze hone me time lagega,
  phir cache se turant milega. Cache server restart par saaf ho jata hai,
  koi nuksaan nahi — dobara analyze ho jayega.
- **Audio sirf Wi-Fi par jata hai**, mobile data par nahi. Analysis ke
  baad server audio delete kar deta hai, sirf chhota sa result rakhta hai.
- **Agar deploy fail ho / server baar-baar restart ho** (512 MB RAM kam
  pad sakti hai): mujhe bata dena, main halka version (bina bade model ke)
  bana dunga. Paisa phir bhi nahi lagega.
- **URL kisi ko mat do:** jiske paas URL hoga wo server use kar sakta hai
  aur tumhari free limit khatam ho sakti hai.
