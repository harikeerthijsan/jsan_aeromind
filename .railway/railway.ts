import { defineRailway, project, service } from "railway/iac";
// This repository manages only its own resources in the environment. Other
// repositories export their own partial name.
// See https://docs.railway.com/infrastructure-as-code#multi-repo-projects
// Keep this line: without it the file claims the whole project, and applying it could delete Postgres and the bucket.
export const partial = "aeromind";
export default defineRailway(() => {
  const aeromind = service("aeromind", {
    build: { buildEnvironment: "V3", builder: "DOCKERFILE", dockerfilePath: "Dockerfile" },
    healthcheck: "/health",
    healthcheckTimeout: 120,
    replicas: { "asia-southeast1-eqsg3a": 1 },
  });

  return project("jsan-aeromind", {
    variables: { managed: false },
    resources: [aeromind],
  });
});
