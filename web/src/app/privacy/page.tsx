export const metadata = { title: "Privacy · EthSL Translator" };

const ITEMS = [
  ["While you translate", "Your camera picture never leaves your device. Your browser finds the positions of your body and hands and sends only those numbers to our recognition server, which does not store them."],
  ["Your account", "When you sign in with Google we keep your name, email address and an internal user ID, so we know who added a video and who is on the team."],
  ["Videos you add", "Videos are stored privately and only after you tick the consent box. Only the team can watch them, to check them and to train the model. In training they carry an anonymous code such as c01, never your name."],
  ["Deleting your data", "You can delete your videos at any time from “My uploads” (coming soon), or ask the team to delete your account. A rejected video is deleted straight away."],
  ["The model and data", "The trained model and the data it learned from are not shared. Some of that data was provided by other researchers for academic use only."],
];

export default function Privacy() {
  return (
    <section className="mx-auto max-w-3xl px-4 py-12 sm:px-6">
      <p className="eyebrow">Privacy</p>
      <h1 className="mt-2 font-display text-4xl font-bold">How we handle your data</h1>
      <p className="mt-4 text-lg text-ink-soft">We keep as little as we can. Here is everything we store and why.</p>
      <div className="mt-8 flex flex-col gap-4">
        {ITEMS.map(([title, text]) => (
          <div key={title} className="card p-6">
            <h2 className="font-display text-xl font-semibold">{title}</h2>
            <p className="mt-2 text-ink-soft">{text}</p>
          </div>
        ))}
      </div>
    </section>
  );
}
