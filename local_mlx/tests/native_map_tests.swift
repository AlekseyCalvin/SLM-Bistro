// Run against an actual map_html payload, with no model or network access.
import AppKit

@main struct NativeMapTests {
    static func main() throws {
        let raw=try String(contentsOfFile:CommandLine.arguments[1],encoding:.utf8)
        guard let payload=NativeMap.payload(in:raw) else{fatalError("map payload was not decoded")}
        precondition(NativeMap.payload(in:"<div>ordinary HTML</div>")==nil)
        let app=NSApplication.shared;app.setActivationPolicy(.accessory)
        let window=NSWindow(contentRect:NSRect(x:0,y:0,width:600,height:400),styleMask:[.titled],backing:.buffered,defer:false)
        let canvas=NativeMapCanvas(payload);window.contentView=canvas;window.orderFront(nil);canvas.display()
        precondition(canvas.pointCount==1 && !canvas.hasNodes)
        var chosen:[[String:Any]]=[];var description=""
        canvas.onChoose={chosen.append($0)};canvas.onDescription={description=$0}
        let middle=canvas.convert(NSPoint(x:canvas.bounds.midX,y:canvas.bounds.midY),to:nil)
        func mouse(_ type:NSEvent.EventType,_ location:NSPoint)->NSEvent {
            NSEvent.mouseEvent(with:type,location:location,modifierFlags:[],timestamp:0,windowNumber:window.windowNumber,context:nil,eventNumber:0,clickCount:1,pressure:1)!
        }
        canvas.mouseMoved(with:mouse(.mouseMoved,middle))
        precondition(description=="Feature α\ncontext")
        canvas.mouseDown(with:mouse(.leftMouseDown,middle));canvas.mouseUp(with:mouse(.leftMouseUp,middle))
        precondition(chosen.count==1 && chosen[0]["kind"] as? String == "point" && chosen[0]["index"] as? Int == 42 && chosen[0]["key"] as? String == "atlas")
        canvas.filter("absent");canvas.display()
        canvas.mouseDown(with:mouse(.leftMouseDown,middle));canvas.mouseUp(with:mouse(.leftMouseUp,middle))
        precondition(chosen.count==1)
        canvas.filter("42");canvas.display()
        canvas.mouseDown(with:mouse(.leftMouseDown,middle));canvas.mouseUp(with:mouse(.leftMouseUp,middle))
        precondition(chosen.count==2)
        let startYaw=canvas.yaw
        canvas.mouseDown(with:mouse(.leftMouseDown,middle));canvas.mouseDragged(with:mouse(.leftMouseDragged,NSPoint(x:middle.x+30,y:middle.y)));canvas.mouseUp(with:mouse(.leftMouseUp,NSPoint(x:middle.x+30,y:middle.y)))
        precondition(canvas.yaw != startYaw && chosen.count==2)
        canvas.scale(100);precondition(canvas.zoom==8);canvas.scale(0.0001);precondition(canvas.zoom==0.25);canvas.reset();precondition(canvas.zoom==1 && canvas.yaw==0.7 && canvas.pitch == -0.32)
        if let image=canvas.bitmapImageRepForCachingDisplay(in:canvas.bounds){canvas.cacheDisplay(in:canvas.bounds,to:image);precondition(image.pixelsWide>0 && image.pixelsHigh>0)}else{fatalError("map did not render")}
        window.close();print("Native map payload, drawing, hover, click, filter, drag and zoom passed")
    }
}
