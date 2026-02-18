#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>

// Simple C function to launch application
extern "C" int launchApplication(const char* appPath, const char** args, int argCount) {
    @autoreleasepool {
        if (!appPath) {
            NSLog(@"ERROR: appPath is NULL");
            return -3;
        }
        
        NSString* appPathStr = [NSString stringWithUTF8String:appPath];
        NSLog(@"Native: launchApplication called with path: %@", appPathStr);
        
        // Check if path exists
        NSFileManager* fileManager = [NSFileManager defaultManager];
        BOOL isDirectory = NO;
        BOOL exists = [fileManager fileExistsAtPath:appPathStr isDirectory:&isDirectory];
        
        if (!exists) {
            NSLog(@"ERROR: Application path does not exist: %@", appPathStr);
            return -4;
        }
        
        if (!isDirectory) {
            NSLog(@"ERROR: Application path is not a directory (should be .app bundle): %@", appPathStr);
            return -5;
        }
        
        NSLog(@"Native: Application path exists and is a directory, proceeding with launch...");

        // Prepare arguments array
        NSMutableArray<NSString*>* arguments = [NSMutableArray array];
        for (int i = 0; i < argCount; i++) {
            if (args[i]) {
                NSString* arg = [NSString stringWithUTF8String:args[i]];
                [arguments addObject:arg];
                NSLog(@"Native: Adding argument: %@", arg);
            }
        }

        // Use NSWorkspace to launch the application
        NSWorkspace* workspace = [NSWorkspace sharedWorkspace];
        NSURL* appURL = [NSURL fileURLWithPath:appPathStr];
        
        NSLog(@"Native: Launching application at URL: %@", appURL);

        NSError* error = nil;
        NSRunningApplication* app = [workspace launchApplicationAtURL:appURL
                                                              options:NSWorkspaceLaunchWithoutActivation | NSWorkspaceLaunchAsync
                                                        configuration:@{NSWorkspaceLaunchConfigurationArguments: arguments}
                                                                error:&error];

        if (error) {
            NSLog(@"ERROR: Failed to launch application: %@", error);
            NSLog(@"   - Error domain: %@", error.domain);
            NSLog(@"   - Error code: %ld", (long)error.code);
            NSLog(@"   - Error userInfo: %@", error.userInfo);
            return -1;
        }

        if (!app) {
            NSLog(@"ERROR: Application launch returned nil (no error reported)");
            return -2;
        }

        NSLog(@"✅ Successfully launched application: %@ (PID: %d)", appPathStr, app.processIdentifier);
        return 0;
    }
}

// Kill Unity application by process name
extern "C" int killApplicationByName(const char* processName) {
    @autoreleasepool {
        if (!processName) {
            NSLog(@"ERROR: processName is NULL");
            return -1;
        }
        
        NSString* processNameStr = [NSString stringWithUTF8String:processName];
        NSLog(@"Native: killApplicationByName called with process name: %@", processNameStr);
        
        // Use NSTask to execute pkill command
        NSTask* task = [[NSTask alloc] init];
        task.launchPath = @"/usr/bin/pkill";
        task.arguments = @[@"-f", processNameStr];
        
        NSPipe* pipe = [NSPipe pipe];
        task.standardOutput = pipe;
        task.standardError = pipe;
        
        @try {
            [task launch];
            [task waitUntilExit];
            
            int exitCode = task.terminationStatus;
            if (exitCode == 0) {
                NSLog(@"✅ Successfully killed processes matching: %@", processNameStr);
            } else if (exitCode == 1) {
                // pkill returns 1 if no processes found - this is OK
                NSLog(@"No processes found matching: %@ (this is OK)", processNameStr);
            } else {
                NSLog(@"⚠️  pkill returned exit code: %d", exitCode);
            }
            return exitCode;
        } @catch (NSException* exception) {
            NSLog(@"ERROR: Exception killing process: %@", exception);
            return -2;
        }
    }
}