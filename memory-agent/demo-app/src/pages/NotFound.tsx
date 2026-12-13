import { Link } from "react-router-dom";

const NotFound = () => (
  <div className="flex h-full flex-col items-center justify-center gap-2">
    <h1 className="text-2xl font-semibold">404</h1>
    <p className="text-sm text-muted-foreground">This page doesn't exist.</p>
    <Link to="/" className="text-sm text-primary hover:underline">
      Back to the chat
    </Link>
  </div>
);

export default NotFound;
