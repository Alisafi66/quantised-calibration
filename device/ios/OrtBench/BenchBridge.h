#import <Foundation/Foundation.h>

// Runs the shared C++ benchmark and returns everything it printed.
//
// `bench_main` writes its JSON to stdout, which is where a command line would
// read it. An iOS app has no console, so stdout is redirected to a file for
// the duration of the call and read back afterwards. The benchmark itself is
// unchanged: it is the same translation unit the Android binary is built from.
NS_ASSUME_NONNULL_BEGIN

@interface BenchBridge : NSObject
+ (NSString *)runWithArguments:(NSArray<NSString *> *)arguments;
@end

NS_ASSUME_NONNULL_END
