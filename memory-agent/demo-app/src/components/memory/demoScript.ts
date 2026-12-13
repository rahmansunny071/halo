export interface DemoStep {
  label: string;
  text?: string;
  action?: "new-session";
  shows: "create" | "profile" | "update" | "recall" | "apply" | "forget" | "abstain" | "session";
}

/** The guided path through the memory lifecycle, used by the presenter chips. */
export const DEMO_STEPS: DemoStep[] = [
  { label: "Introduce yourself", text: "Hi! I live in Berlin and my sister's name is Maya.", shows: "create" },
  { label: "A lasting constraint", text: "I'm vegetarian and allergic to peanuts.", shows: "profile" },
  { label: "A preference", text: "I love spicy Thai food.", shows: "create" },
  { label: "Next day, new session", action: "new-session", shows: "session" },
  { label: "Something changed", text: "I just moved to Lisbon from Berlin.", shows: "update" },
  { label: "Ask about the past", text: "Where did I live before?", shows: "recall" },
  { label: "Use what it knows", text: "Can you recommend a restaurant for dinner tonight?", shows: "apply" },
  { label: "Forget something", text: "Please forget my sister's name.", shows: "forget" },
  { label: "Check it's gone", text: "What's my sister's name?", shows: "abstain" },
  { label: "Cook instead", text: "What should I cook tonight?", shows: "apply" },
];
