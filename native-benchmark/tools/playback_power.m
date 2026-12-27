// Mean power over some seconds: CPU energy of the given processes and GPU energy of the whole Mac.
// Neural Engine power is not included, because reading it needs root (see coreml_power.sh).
//   clang -O2 -fobjc-arc -framework Foundation tools/playback_power.m -o build/playback-power
//   build/playback-power SECONDS PID...
#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include <libproc.h>

static double cpuJoules(int argc, char **argv) {
    double joules = 0;
    for (int i = 2; i < argc; i++) {
        struct rusage_info_v6 r = {0};
        if (!proc_pid_rusage(atoi(argv[i]), RUSAGE_INFO_V6, (rusage_info_t *)&r)) joules += r.ri_energy_nj * 1e-9;
    }
    return joules;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        void *lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW);
        if (argc < 2 || !lib) { fputs("usage: playback-power SECONDS PID...\n", stderr); return 1; }
        CFMutableDictionaryRef (*copyChannels)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t) =
            dlsym(lib, "IOReportCopyChannelsInGroup");
        CFTypeRef (*subscribe)(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef) =
            dlsym(lib, "IOReportCreateSubscription");
        CFDictionaryRef (*sample)(CFTypeRef, CFMutableDictionaryRef, CFTypeRef) = dlsym(lib, "IOReportCreateSamples");
        CFDictionaryRef (*difference)(CFDictionaryRef, CFDictionaryRef, CFTypeRef) = dlsym(lib, "IOReportCreateSamplesDelta");
        CFStringRef (*channelName)(CFDictionaryRef) = dlsym(lib, "IOReportChannelGetChannelName");
        CFStringRef (*unitLabel)(CFDictionaryRef) = dlsym(lib, "IOReportChannelGetUnitLabel");
        int64_t (*integerValue)(CFDictionaryRef, int) = dlsym(lib, "IOReportSimpleGetIntegerValue");

        CFMutableDictionaryRef subscribed = NULL;
        CFTypeRef subscription = subscribe(NULL, copyChannels(CFSTR("Energy Model"), NULL, 0, 0, 0), &subscribed, 0, NULL);
        CFDictionaryRef before = sample(subscription, subscribed, NULL);
        double cpu = cpuJoules(argc, argv), start = CFAbsoluteTimeGetCurrent();
        [NSThread sleepForTimeInterval:atof(argv[1])];
        CFDictionaryRef after = sample(subscription, subscribed, NULL);
        cpu = cpuJoules(argc, argv) - cpu;
        double seconds = CFAbsoluteTimeGetCurrent() - start, gpu = 0;
        for (NSDictionary *channel in ((__bridge NSDictionary *)difference(before, after, NULL))[@"IOReportChannels"]) {
            CFDictionaryRef c = (__bridge CFDictionaryRef)channel;
            if (![(__bridge NSString *)channelName(c) isEqual:@"GPU Energy"]) continue;
            NSString *unit = (__bridge NSString *)unitLabel(c);
            gpu += integerValue(c, 0) * ([unit hasPrefix:@"mJ"] ? 1e-3 : [unit hasPrefix:@"uJ"] ? 1e-6 : 1e-9);
        }
        printf("{\"cpuW\":%.3f,\"gpuW\":%.3f}\n", cpu / seconds, gpu / seconds);
    }
}
