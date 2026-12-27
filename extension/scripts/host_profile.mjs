import { mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { join, resolve } from 'node:path';
export function registerTestHost(dir, id) {
  if (!process.env.VSR_NATIVE) return;
  const folder = join(dir, 'NativeMessagingHosts');
  const name = 'com.metalvsr.coreml';
  const path = resolve(process.env.VSR_HOST || '../native-benchmark/build/host/metal-vsr-host');
  if (!existsSync(path)) throw Error('Build native host first');
  mkdirSync(folder, { recursive: true });
  writeFileSync(
    join(folder, name + '.json'),
    JSON.stringify({
      name,
      description: 'Local VSR benchmark',
      type: 'stdio',
      path,
      allowed_origins: ['chrome-extension://' + id + '/'],
    }),
  );
  console.log('Test host registered for', id);
}
