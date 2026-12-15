import { PredictWorkspace } from "@/components/predict-workspace";
import { ThemeToggle } from "@/components/theme-toggle";

export default function Home() {
  return (
    <div className="mx-auto flex w-full max-w-[960px] flex-1 flex-col px-4 sm:px-6">
      <header className="sticky top-0 z-10 -mx-4 flex h-12 items-center justify-between border-b border-border bg-background/85 px-4 backdrop-blur-md sm:-mx-6 sm:h-14 sm:px-6">
        <h1 className="text-[13px] font-medium tracking-tight text-foreground sm:text-sm">
          Rice Leaf Disease
        </h1>
        <ThemeToggle />
      </header>

      <main className="flex flex-1 flex-col py-6 sm:py-10">
        <PredictWorkspace />
      </main>
    </div>
  );
}
