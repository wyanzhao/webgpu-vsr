import SafariServices

/// Required principal class of a Safari web extension. The extension does not use native
/// messaging (`browser.runtime.sendNativeMessage`), so every request completes empty.
class SafariWebExtensionHandler: NSObject, NSExtensionRequestHandling {
    func beginRequest(with context: NSExtensionContext) {
        context.completeRequest(returningItems: [], completionHandler: nil)
    }
}
