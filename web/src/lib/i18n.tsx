"use client";

// The website's text in English and Amharic. The language is picked by the header's switch,
// remembered in this browser, and starts in Amharic on devices set to Amharic.
// (The Admin page, for the team, stays in English.)

import { createContext, useCallback, useContext, useEffect, useId, useState, type ReactNode } from "react";

export type Lang = "en" | "am";

/** "A, B or C" / "ሀ፣ ለ ወይም ሐ" */
const listEn = (xs: string[]) => (xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} or ${xs[xs.length - 1]}`);
const listAm = (xs: string[]) => (xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join("፣ ")} ወይም ${xs[xs.length - 1]}`);

const en = {
  languageName: "English",
  switchTo: "አማርኛ",
  nav: { translate: "Translate", contribute: "Add a video", uploads: "My uploads", admin: "Admin", privacy: "Privacy" },
  header: { signIn: "Sign in with Google", signOut: "Sign out", menu: "Menu", signedInAdmin: "Signed in as admin", language: "Language" },
  theme: { system: "Theme: same as this device", light: "Theme: light", dark: "Theme: dark" },
  footer: "A HiLCoE senior project. It recognises 75 words and is not a replacement for an interpreter.",
  home: {
    eyebrow: "Ethiopian Sign Language → Amharic",
    title: "Sign in front of your camera. Read and hear it in Amharic.",
    lead: "The EthSL Translator recognises 75 everyday signs live in your browser and turns them into Amharic text and speech, including short phrases such as “How are you?”.",
    open: "Open the translator",
    signInToStart: "Sign in with Google to start",
    dataLink: "How we handle your data",
    demoStatus: "READY · raise your hands and sign",
    demoSure: "96% sure",
    facts: ["EthSL words", "short phrases", "right for a person it has never seen", "seconds of video stored while translating"],
    howEyebrow: "How it works",
    howTitle: "Four steps, no installation",
    step: (n: number) => `Step ${n}`,
    steps: [
      ["Sign in with Google", "We keep only your name and email."],
      ["Allow the camera", "The video stays on your device. Only the positions of your body and hands are sent."],
      ["Sign one word at a time", "Lower your hands, or hold them still, after each sign."],
      ["Read it and hear it", "The Amharic word or phrase appears and is spoken aloud."],
    ] as [string, string][],
  },
  gate: {
    checking: "Checking your sign-in…",
    title: "Sign in to continue",
    failed: (e: string) => `Sign-in didn't work: ${e}`,
    teamTitle: "Team only",
    teamText: "This page is for the EthSL Translator team.",
  },
  status: { pending: "Waiting for review", approved: "Approved", rejected: "Rejected" },
  translate: {
    eyebrow: "Translate",
    title: "Sign in front of your camera",
    lead: "Keep your head, shoulders and both hands in view, in good light. Make one sign, then lower your hands or hold them still for half a second.",
    gate: "We use your Google account only to know who is using it. Your video stays on your device.",
    noBody: "Step into view of the camera",
    ready: "Ready · raise your hands and sign",
    signing: "Signing… lower your hands when done",
    recognising: "Recognising…",
    notSure: (guesses: string[]) => (guesses.length ? `Not sure – maybe ${listEn(guesses)}?` : "Not sure"),
    sure: (pct: number) => `${pct}% sure`,
    empty: "Sign one word, then lower your hands. The word appears here.",
    maybe: "Maybe:",
    history: "History",
    nothingYet: "Nothing yet.",
    reset: "Reset",
    clear: "Clear history",
    speechOn: "Speech on",
    speechOff: "Speech off",
    canvas: "Your camera",
    cameraTitle: "The camera isn’t available",
    cameraText: "Allow camera access in your browser’s address bar, close other apps using the camera, then reload the page.",
    cameraDenied: "Camera access was blocked. Tap the icon to the left of the web address, allow the camera, then reload the page. On Android, also check Settings › Apps › your browser › Permissions › Camera.",
    cameraBusy: "Another app is using the camera. Close it, then reload the page.",
    trackerTitle: "Hand tracking couldn’t load",
    trackerText: "Check your internet connection and reload the page.",
    signedOutTitle: "Please sign in again",
    signedOutText: "Your sign-in has expired. Sign in with Google to continue.",
    offlineTitle: "Reconnecting…",
    offlineText: "The connection to the recognition server dropped. Trying again.",
    starting: "Starting the camera…",
    tracking: "Loading hand tracking…",
    preparing: "Downloaded. Getting hand tracking ready; on a phone this can take a minute.",
    downloading: (pct: number) => `Downloading ${pct}% of about 16 MB. The first visit can take a few minutes on mobile data; after that it loads from your device.`,
    connecting: "Connecting to the recognition server…",
    waking: "The server is waking up. The first visit after a quiet spell can take up to two minutes.",
    fewSeconds: "This takes a few seconds.",
  },
  words: {
    title: "Words and phrases it knows",
    error: "Could not load the list. Try again in a moment.",
    loading: "Loading…",
    phrases: "Phrases · sign the words one after another, in any order",
    categories: { feelings: "Feelings", questions: "Questions", actions: "Actions", social: "Social", descriptive: "Descriptive", everyday: "Everyday" } as Record<string, string>,
  },
  contribute: {
    eyebrow: "Add a video",
    title: "Help the translator learn",
    lead: "Record yourself signing one word several times. The team checks every video before it is used to train the model, and only the team can watch it.",
    gate: "Sign in so we know which videos are yours. You can delete them at any time.",
    tips: [
      "Hold the phone sideways (landscape), at chest height, about 1.5 m away.",
      "Keep your head, shoulders and both hands in the picture, in good light.",
      "Sign the same word 10–15 times. Lower your hands fully to your sides between signs.",
      "One word per video, at most 3 minutes.",
    ],
    step1: "1. Which word will you sign?",
    choose: "Choose a word…",
    loadingWords: "Loading the words…",
    newWord: "A word that isn't in the list…",
    amharicLabel: "The word in Amharic",
    englishLabel: "Its meaning in English",
    amharicPlaceholder: "ለምሳሌ፦ ሰላም",
    englishPlaceholder: "e.g. Hello",
    step2: "2. Record the video",
    record: "Record with my camera",
    recordAgain: "Record again",
    chooseFile: "Choose a video file",
    chooseAnother: "Choose another file",
    stop: "Stop recording",
    notVideo: "Please choose a video file.",
    tooBig: "That video is larger than 100 MB. Please record a shorter one.",
    noCamera: "Could not open the camera. Allow camera access, or choose a video file instead.",
    step3: "3. Send it",
    consent: "I agree that the EthSL Translator team may store this video privately and use it to train the model. Only the team can watch it, it is used under an anonymous code (never my name), and I can delete it at any time from My uploads.",
    uploading: (p: number) => `Uploading… ${p}%`,
    saving: "Saving…",
    send: "Send the video",
    needWord: "Choose a word first.",
    needNewWord: "Type the new word in Amharic and English first.",
    needVideo: "Record or choose a video first.",
    needConsent: "Tick the consent box first.",
    uploadFailed: "The upload failed. Please try again.",
    uploadOffline: "The upload failed. Check your internet connection and try again.",
    thanks: "Thank you!",
    waiting: "is waiting for the team to review it. You can see it, and delete it, in My uploads.",
    yourVideoOf: "Your video of",
    another: "Add another video",
  },
  uploads: {
    eyebrow: "My uploads",
    title: "Your videos",
    lead: "Only you and the team can watch them. Delete any of them at any time.",
    gate: "Sign in to see the videos you added.",
    loading: "Loading…",
    none: "You haven't added any videos yet.",
    first: "Add your first one",
    deleted: "Video deleted",
    newWord: "new word",
    note: "Team note:",
    delete: "Delete",
    confirmDelete: (w: string) => `Delete your video of ${w}? This can't be undone.`,
    deleteFailed: "Could not delete it.",
    accountTitle: "Delete my account",
    accountText: "Deletes every video you added and your sign-in. Copies the team already took for training are deleted the next time the team updates its training data. A model trained before that can't unlearn them.",
    accountConfirm: "Delete your account? Every video you added and your sign-in are deleted for good.",
    accountFailed: "Could not delete the account.",
    deleting: "Deleting…",
  },
  duration: (s: number) => (s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`),
};

export type Messages = typeof en;

const am: Messages = {
  languageName: "አማርኛ",
  switchTo: "English",
  nav: { translate: "ተርጉም", contribute: "ቪዲዮ ያክሉ", uploads: "የእኔ ቪዲዮዎች", admin: "አስተዳዳሪ", privacy: "ግላዊነት" },
  header: { signIn: "በጉግል ይግቡ", signOut: "ይውጡ", menu: "ምናሌ", signedInAdmin: "እንደ አስተዳዳሪ ገብተዋል", language: "ቋንቋ" },
  theme: { system: "ገጽታ፦ እንደ መሣሪያው", light: "ገጽታ፦ ብሩህ", dark: "ገጽታ፦ ጨለማ" },
  footer: "የHiLCoE የመመረቂያ ፕሮጀክት። 75 ቃላትን ይለያል፤ የአስተርጓሚን ቦታ አይተካም።",
  home: {
    eyebrow: "የኢትዮጵያ ምልክት ቋንቋ → አማርኛ",
    title: "በካሜራዎ ፊት ምልክት ያሳዩ። በአማርኛ ያንብቡት፣ ይስሙትም።",
    lead: "EthSL Translator 75 የዕለት ተዕለት ምልክቶችን በአሳሽዎ ውስጥ በቀጥታ ይለያል፤ ወደ አማርኛ ጽሑፍና ድምፅም ይቀይራቸዋል። እንደ «እንዴት ነህ?» ያሉ አጫጭር ሐረጎችንም ይለያል።",
    open: "ተርጓሚውን ይክፈቱ",
    signInToStart: "ለመጀመር በጉግል ይግቡ",
    dataLink: "ውሂብዎን እንዴት እንደምንይዝ",
    demoStatus: "ዝግጁ · እጆችዎን አንሥተው ምልክት ያሳዩ",
    demoSure: "96% እርግጠኛ",
    facts: ["የEthSL ቃላት", "አጫጭር ሐረጎች", "ታይቶ ለማያውቅ ሰው ትክክል", "ሲተረጉሙ የሚቀመጥ ቪዲዮ (ሰከንድ)"],
    howEyebrow: "እንዴት ይሠራል",
    howTitle: "አራት ደረጃዎች፣ ምንም መጫን አያስፈልግም",
    step: (n: number) => `ደረጃ ${n}`,
    steps: [
      ["በጉግል ይግቡ", "ስምዎንና ኢሜይልዎን ብቻ እናስቀምጣለን።"],
      ["ካሜራውን ይፍቀዱ", "ቪዲዮው ከመሣሪያዎ አይወጣም። የሚላከው የሰውነትዎና የእጆችዎ ቦታዎች ብቻ ናቸው።"],
      ["አንድ ጊዜ አንድ ቃል ያሳዩ", "ከእያንዳንዱ ምልክት በኋላ እጆችዎን ዝቅ ያድርጉ ወይም ዝም ብለው ይያዙ።"],
      ["ያንብቡት፣ ይስሙትም", "የአማርኛው ቃል ወይም ሐረግ ይታያል፤ በድምፅም ይነበባል።"],
    ],
  },
  gate: {
    checking: "መግባትዎን በማረጋገጥ ላይ…",
    title: "ለመቀጠል ይግቡ",
    failed: (e: string) => `መግባት አልተሳካም፦ ${e}`,
    teamTitle: "ለቡድኑ ብቻ",
    teamText: "ይህ ገጽ ለEthSL Translator ቡድን ነው።",
  },
  status: { pending: "ግምገማ በመጠባበቅ ላይ", approved: "ጸድቋል", rejected: "ውድቅ ተደርጓል" },
  translate: {
    eyebrow: "ትርጉም",
    title: "በካሜራዎ ፊት ምልክት ያሳዩ",
    lead: "ራስዎ፣ ትከሻዎና ሁለቱም እጆችዎ በጥሩ ብርሃን እንዲታዩ ያድርጉ። አንድ ምልክት ያሳዩ፤ ከዚያ እጆችዎን ዝቅ ያድርጉ ወይም ለግማሽ ሰከንድ ዝም ብለው ይያዙ።",
    gate: "የጉግል መለያዎን የምንጠቀመው ማን እንደሚጠቀም ለማወቅ ብቻ ነው። ቪዲዮዎ ከመሣሪያዎ አይወጣም።",
    noBody: "ወደ ካሜራው እይታ ይግቡ",
    ready: "ዝግጁ · እጆችዎን አንሥተው ምልክት ያሳዩ",
    signing: "ምልክት በማሳየት ላይ… ሲጨርሱ እጆችዎን ዝቅ ያድርጉ",
    recognising: "በመለየት ላይ…",
    notSure: (guesses: string[]) => (guesses.length ? `እርግጠኛ አይደለሁም – ምናልባት ${listAm(guesses)}?` : "እርግጠኛ አይደለሁም"),
    sure: (pct: number) => `${pct}% እርግጠኛ`,
    empty: "አንድ ቃል ያሳዩ፤ ከዚያ እጆችዎን ዝቅ ያድርጉ። ቃሉ እዚህ ይታያል።",
    maybe: "ምናልባት፦",
    history: "ታሪክ",
    nothingYet: "እስካሁን ምንም የለም።",
    reset: "እንደገና ጀምር",
    clear: "ታሪኩን አጽዳ",
    speechOn: "ድምፅ በርቷል",
    speechOff: "ድምፅ ጠፍቷል",
    canvas: "ካሜራዎ",
    cameraTitle: "ካሜራው አይገኝም",
    cameraText: "በአሳሽዎ የአድራሻ አሞሌ ላይ የካሜራ ፈቃድ ይስጡ፣ ካሜራውን የሚጠቀሙ ሌሎች መተግበሪያዎችን ይዝጉ፣ ከዚያ ገጹን እንደገና ይጫኑ።",
    cameraDenied: "የካሜራ ፈቃድ ተከልክሏል። ከድረ-ገጹ አድራሻ በስተግራ ያለውን ምልክት ይንኩ፣ ካሜራውን ይፍቀዱ፣ ከዚያ ገጹን እንደገና ይጫኑ። በአንድሮይድ ላይ Settings › Apps › አሳሽዎ › Permissions › Camera ን ደግሞ ያረጋግጡ።",
    cameraBusy: "ሌላ መተግበሪያ ካሜራውን እየተጠቀመ ነው። ያንን ይዝጉና ገጹን እንደገና ይጫኑ።",
    trackerTitle: "የእጅ መከታተያው መጫን አልቻለም",
    trackerText: "የኢንተርኔት ግንኙነትዎን ያረጋግጡና ገጹን እንደገና ይጫኑ።",
    signedOutTitle: "እባክዎ እንደገና ይግቡ",
    signedOutText: "የመግቢያዎ ጊዜ አልፏል። ለመቀጠል በጉግል ይግቡ።",
    offlineTitle: "እንደገና በመገናኘት ላይ…",
    offlineText: "ከመለያ አገልጋዩ ጋር ያለው ግንኙነት ተቋርጧል። እንደገና በመሞከር ላይ።",
    starting: "ካሜራውን በማስጀመር ላይ…",
    tracking: "የእጅ መከታተያውን በመጫን ላይ…",
    preparing: "ወርዷል። የእጅ መከታተያው እየተዘጋጀ ነው፤ በስልክ ላይ አንድ ደቂቃ ያህል ሊወስድ ይችላል።",
    downloading: (pct: number) => `ከ16 ሜባ ገደማ ${pct}% ወርዷል። የመጀመሪያው ጉብኝት በሞባይል ዳታ ጥቂት ደቂቃዎች ሊወስድ ይችላል፤ ከዚያ በኋላ ከመሣሪያዎ ይጫናል።`,
    connecting: "ከመለያ አገልጋዩ ጋር በመገናኘት ላይ…",
    waking: "አገልጋዩ እየነቃ ነው። ለረጅም ጊዜ ጸጥ ካለ በኋላ የመጀመሪያው ጉብኝት እስከ ሁለት ደቂቃ ሊወስድ ይችላል።",
    fewSeconds: "ይህ ጥቂት ሰከንዶች ይወስዳል።",
  },
  words: {
    title: "የሚያውቃቸው ቃላትና ሐረጎች",
    error: "ዝርዝሩን መጫን አልተቻለም። ትንሽ ቆይተው እንደገና ይሞክሩ።",
    loading: "በመጫን ላይ…",
    phrases: "ሐረጎች · ቃላቱን አንዱን ከሌላው በኋላ፣ በማንኛውም ቅደም ተከተል ያሳዩ",
    categories: { feelings: "ስሜቶች", questions: "ጥያቄዎች", actions: "ድርጊቶች", social: "ማኅበራዊ", descriptive: "ገላጭ", everyday: "የዕለት ተዕለት" },
  },
  contribute: {
    eyebrow: "ቪዲዮ ያክሉ",
    title: "ተርጓሚው እንዲማር ይርዱ",
    lead: "አንድን ቃል ብዙ ጊዜ ሲያሳዩ ራስዎን ይቅረጹ። ቡድኑ እያንዳንዱን ቪዲዮ ሞዴሉን ለማሰልጠን ከመጠቀሙ በፊት ይመረምራል፤ ሊያየው የሚችለውም ቡድኑ ብቻ ነው።",
    gate: "የትኞቹ ቪዲዮዎች የእርስዎ እንደሆኑ እንድናውቅ ይግቡ። በማንኛውም ጊዜ ሊሰርዟቸው ይችላሉ።",
    tips: [
      "ስልኩን በጎን (በአግድም) ይያዙ፤ በደረት ከፍታ፣ 1.5 ሜትር ያህል ርቀው።",
      "ራስዎ፣ ትከሻዎና ሁለቱም እጆችዎ በጥሩ ብርሃን በምስሉ ውስጥ ይሁኑ።",
      "አንዱን ቃል 10–15 ጊዜ ያሳዩ። በምልክቶች መካከል እጆችዎን ሙሉ በሙሉ ወደ ጎንዎ ዝቅ ያድርጉ።",
      "በአንድ ቪዲዮ አንድ ቃል፣ ቢበዛ 3 ደቂቃ።",
    ],
    step1: "1. የትኛውን ቃል ያሳያሉ?",
    choose: "ቃል ይምረጡ…",
    loadingWords: "ቃላቱን በመጫን ላይ…",
    newWord: "በዝርዝሩ ውስጥ የሌለ ቃል…",
    amharicLabel: "ቃሉ በአማርኛ",
    englishLabel: "ትርጉሙ በእንግሊዝኛ",
    amharicPlaceholder: "ለምሳሌ፦ ሰላም",
    englishPlaceholder: "ለምሳሌ፦ Hello",
    step2: "2. ቪዲዮውን ይቅረጹ",
    record: "በካሜራዬ ቅረጽ",
    recordAgain: "እንደገና ቅረጽ",
    chooseFile: "የቪዲዮ ፋይል ምረጥ",
    chooseAnother: "ሌላ ፋይል ምረጥ",
    stop: "መቅረጽ አቁም",
    notVideo: "እባክዎ የቪዲዮ ፋይል ይምረጡ።",
    tooBig: "ቪዲዮው ከ100 ሜባ ይበልጣል። እባክዎ አጠር ያለ ይቅረጹ።",
    noCamera: "ካሜራውን መክፈት አልተቻለም። የካሜራ ፈቃድ ይስጡ፣ ወይም የቪዲዮ ፋይል ይምረጡ።",
    step3: "3. ይላኩት",
    consent: "የEthSL Translator ቡድን ይህን ቪዲዮ በግል እንዲያስቀምጥና ሞዴሉን ለማሰልጠን እንዲጠቀምበት እስማማለሁ። ሊያየው የሚችለው ቡድኑ ብቻ ነው፤ የሚጠቀመውም በስም-አልባ ኮድ ነው (በስሜ አይደለም)፤ በማንኛውም ጊዜም ከ«የእኔ ቪዲዮዎች» ልሰርዘው እችላለሁ።",
    uploading: (p: number) => `በመስቀል ላይ… ${p}%`,
    saving: "በማስቀመጥ ላይ…",
    send: "ቪዲዮውን ላክ",
    needWord: "መጀመሪያ ቃል ይምረጡ።",
    needNewWord: "መጀመሪያ አዲሱን ቃል በአማርኛና በእንግሊዝኛ ይጻፉ።",
    needVideo: "መጀመሪያ ቪዲዮ ይቅረጹ ወይም ይምረጡ።",
    needConsent: "መጀመሪያ የፈቃድ ሳጥኑን ምልክት ያድርጉ።",
    uploadFailed: "መስቀሉ አልተሳካም። እባክዎ እንደገና ይሞክሩ።",
    uploadOffline: "መስቀሉ አልተሳካም። የኢንተርኔት ግንኙነትዎን ያረጋግጡና እንደገና ይሞክሩ።",
    thanks: "እናመሰግናለን!",
    waiting: "ቡድኑ እስኪገመግመው እየጠበቀ ነው። በ«የእኔ ቪዲዮዎች» ሊያዩትና ሊሰርዙት ይችላሉ።",
    yourVideoOf: "የላኩት ቪዲዮ፦",
    another: "ሌላ ቪዲዮ ያክሉ",
  },
  uploads: {
    eyebrow: "የእኔ ቪዲዮዎች",
    title: "ቪዲዮዎችዎ",
    lead: "ሊያዩዋቸው የሚችሉት እርስዎና ቡድኑ ብቻ ናቸው። ማንኛውንም በማንኛውም ጊዜ ይሰርዙ።",
    gate: "ያከሏቸውን ቪዲዮዎች ለማየት ይግቡ።",
    loading: "በመጫን ላይ…",
    none: "እስካሁን ምንም ቪዲዮ አላከሉም።",
    first: "የመጀመሪያዎን ያክሉ",
    deleted: "ቪዲዮው ተሰርዟል",
    newWord: "አዲስ ቃል",
    note: "የቡድኑ ማስታወሻ፦",
    delete: "ሰርዝ",
    confirmDelete: (w: string) => `የ${w} ቪዲዮዎን ይሰርዙ? ይህ ሊቀለበስ አይችልም።`,
    deleteFailed: "መሰረዝ አልተቻለም።",
    accountTitle: "መለያዬን ሰርዝ",
    accountText: "ያከሏቸውን ቪዲዮዎች በሙሉና መግቢያዎን ይሰርዛል። ቡድኑ ለሥልጠና የወሰዳቸው ቅጂዎች ቡድኑ የሥልጠና ውሂቡን በሚያዘምንበት በሚቀጥለው ጊዜ ይሰረዛሉ። ከዚያ በፊት የሰለጠነ ሞዴል ግን የተማረውን ሊረሳ አይችልም።",
    accountConfirm: "መለያዎን ይሰርዙ? ያከሏቸው ቪዲዮዎች በሙሉና መግቢያዎ ለዘለቄታው ይሰረዛሉ።",
    accountFailed: "መለያውን መሰረዝ አልተቻለም።",
    deleting: "በመሰረዝ ላይ…",
  },
  duration: (s: number) => (s < 60 ? `${Math.round(s)} ሰከንድ` : `${Math.floor(s / 60)} ደቂቃ ${Math.round(s % 60)} ሰከንድ`),
};

const MESSAGES: Record<Lang, Messages> = { en, am };

type I18n = { lang: Lang; t: Messages; setLang: (l: Lang) => void; date: (iso: string) => string };
const I18nContext = createContext<I18n | null>(null);

export function I18nProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>("en");

  useEffect(() => {
    let saved: string | null = null;
    try { saved = localStorage.getItem("lang"); } catch {}
    const start: Lang = saved === "am" || saved === "en" ? saved : navigator.language?.toLowerCase().startsWith("am") ? "am" : "en";
    setLangState(start);
  }, []);

  useEffect(() => { document.documentElement.lang = lang; }, [lang]);

  const setLang = useCallback((l: Lang) => {
    setLangState(l);
    try { localStorage.setItem("lang", l); } catch {}
  }, []);

  const date = useCallback((iso: string) =>
    new Date(iso).toLocaleDateString(lang === "am" ? "am-ET" : "en-GB", { day: "numeric", month: "short", year: "numeric" }), [lang]);

  return <I18nContext.Provider value={{ lang, t: MESSAGES[lang], setLang, date }}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18n {
  const c = useContext(I18nContext);
  if (!c) throw new Error("useI18n outside I18nProvider");
  return c;
}

/** The UK flag for English, the Ethiopian flag for Amharic (drawn, since flag emoji show as letters on Windows). */
function Flag({ lang }: { lang: Lang }) {
  const id = useId().replace(/:/g, "");
  if (lang === "am")
    return (
      <svg viewBox="0 0 12 6" width="20" height="10" aria-hidden="true" className="shrink-0 rounded-[2px] ring-1 ring-black/10">
        <rect width="12" height="2" fill="#078930" />
        <rect y="2" width="12" height="2" fill="#FCDD09" />
        <rect y="4" width="12" height="2" fill="#DA121A" />
        <circle cx="6" cy="3" r="1.75" fill="#0F47AF" />
        <path d="M6 1.75l.29.9h.95l-.77.56.3.9L6 3.55l-.77.56.3-.9-.77-.56h.95z" fill="#FCDD09" />
      </svg>
    );
  return (
    <svg viewBox="0 0 60 30" width="20" height="10" aria-hidden="true" className="shrink-0 rounded-[2px] ring-1 ring-black/10">
      <clipPath id={`t${id}`}><path d="M30,15 h30 v15 z v15 h-30 z h-30 v-15 z v-15 h30 z" /></clipPath>
      <rect width="60" height="30" fill="#012169" />
      <path d="M0,0 L60,30 M60,0 L0,30" stroke="#fff" strokeWidth="6" />
      <path d="M0,0 L60,30 M60,0 L0,30" clipPath={`url(#t${id})`} stroke="#C8102E" strokeWidth="4" />
      <path d="M30,0 v30 M0,15 h60" stroke="#fff" strokeWidth="10" />
      <path d="M30,0 v30 M0,15 h60" stroke="#C8102E" strokeWidth="6" />
    </svg>
  );
}

const OPTIONS: { lang: Lang; short: string; name: string }[] = [
  { lang: "en", short: "EN", name: "English" },
  { lang: "am", short: "አም", name: "አማርኛ" },
];

/** EN | አም, each with its flag; the current language is highlighted. */
export function LanguageToggle({ withLabel = false }: { withLabel?: boolean }) {
  const { lang, t, setLang } = useI18n();
  return (
    <div role="group" aria-label={t.header.language}
      className={`flex gap-0.5 rounded-lg border border-paper-line bg-paper-deep p-0.5 ${withLabel ? "mt-2 w-full" : ""}`}>
      {OPTIONS.map((o) => (
        <button key={o.lang} onClick={() => setLang(o.lang)} aria-pressed={lang === o.lang} lang={o.lang} title={o.name}
          className={`flex flex-1 items-center justify-center gap-1.5 rounded-md px-2 py-1 text-xs font-semibold transition ${
            lang === o.lang ? "bg-paper-card text-ink shadow-sm" : "text-ink-soft hover:text-ink"}`}>
          <Flag lang={o.lang} />
          <span>{withLabel ? o.name : o.short}</span>
        </button>
      ))}
    </div>
  );
}
